"""Optional Router hints on the direct linker's existing Mooncake client."""

import hashlib
import hmac
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict

import zmq

logger = logging.getLogger(__name__)
_BATCH = 1024
_MAX_RECEIPTS = 1024
_PAGE = re.compile("[0-9a-f]{64}")
_SESSION_CALLS = {
    "session_pin": "pin_kv_session",
    "unpin": "unpin_kv_session",
    "close": "close_kv_session",
}


class HintReceiver:
    def __init__(self, storage, config_path, layout):
        with open(config_path) as config_file:
            config = json.load(config_file)
        self.store = storage.store
        self.endpoint = config["endpoint"]
        self.secret = config["secret"].encode()
        self.limit = int(config.get("max_objects", 65536))
        if not self.endpoint.startswith("tcp://") or not self.secret or self.limit <= 0:
            raise ValueError("Invalid session hint endpoint, secret or object limit")
        self.prefix = layout["key_prefix"]
        self.pools = layout["pools"]
        self.suffixes = {suffix for pool in self.pools for suffix in pool["suffixes"]}
        if (
            not self.pools
            or not all(pool["suffixes"] for pool in self.pools)
            or not config["workers"]
        ):
            raise ValueError("Session hints require storage keys and workers")
        self.domain = {
            "pool": config["pool"],
            "tenant": storage.config.tenant_id,
            "namespace": config["namespace"],
            "layout_id": hashlib.sha256(
                json.dumps(layout, sort_keys=True).encode()
            ).hexdigest(),
            "page_size": layout["page_size"],
            "windows": {pool["pool"]: pool["trailing_pages"] for pool in self.pools},
        }

        # The upstream SSD API and the session RPCs can ship independently.
        actions = []
        tiers = {}
        if storage.enable_ssd_prefetch:
            from mooncake.store import ExistOptions

            self.options = ExistOptions()
            self.options.prefetch_to_memory = True
            tiers.update(source="storage_ssd", destination="storage_dram")
            if getattr(storage, "use_probe_key", True) and hasattr(
                self.store, "batch_probe_key"
            ):
                actions.append("prefetch")
            if hasattr(self.store, "list_kv_session_keys"):
                actions.append("session_prefetch")
        if storage.session_membership:
            actions.append("attach")
            if all(hasattr(self.store, method) for method in _SESSION_CALLS.values()):
                actions.extend(_SESSION_CALLS)
                tiers.update(location="storage", protection="eviction_priority")
        if "actions" in config:
            actions = [action for action in actions if action in config["actions"]]
        if not actions:
            raise ValueError(
                "No requested hint actions supported by this Mooncake client"
            )
        self.registration = {
            "kind": "register",
            "backend": "mooncake",
            "role": "linker",
            "workers": config["workers"],
            "domain": self.domain,
            "tiers": tiers,
            "actions": actions,
        }
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name="mooncake-hints", daemon=True
        )

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()

    def _run(self):
        identity = uuid.uuid4().hex.encode()
        replies = OrderedDict()

        def sign(payload):
            return hmac.digest(self.secret, identity + payload, "sha256")

        def send(message):
            payload = json.dumps(message).encode()
            socket.send_multipart([sign(payload), payload])

        with zmq.Context.instance().socket(zmq.DEALER) as socket:
            socket.identity = identity
            socket.linger = 0
            socket.immediate = 1
            socket.sndtimeo = 100
            socket.sndhwm = socket.rcvhwm = 32
            socket.maxmsgsize = 8 << 20
            socket.connect(self.endpoint)
            next_register = 0
            while not self.stop.is_set():
                try:
                    if time.monotonic() >= next_register:
                        next_register = time.monotonic() + 1
                        send(self.registration)
                    if not socket.poll(100):
                        continue
                    signature, payload = socket.recv_multipart()
                    if not hmac.compare_digest(signature, sign(payload)):
                        continue
                    request = json.loads(payload)
                    request_id = request["id"]
                    if request_id not in replies:
                        replies[request_id] = self._execute(request)
                        if len(replies) > _MAX_RECEIPTS:
                            replies.popitem(last=False)
                    send(
                        {
                            "kind": "reply",
                            "id": request_id,
                            "update": replies[request_id],
                        }
                    )
                except zmq.Again:
                    continue
                except (KeyError, ValueError, TypeError):
                    logger.warning("Invalid Router hint", exc_info=True)

    def _execute(self, request):
        try:
            action = request["action"]
            if (
                request["domain"] != self.domain
                or action not in self.registration["actions"]
            ):
                return {"status": "unsupported"}
            deadline = request["deadline_ms"]
            if self._expired(deadline):
                return {"status": "deferred", "code": "expired"}
            session = request["session_id"]
            if action in _SESSION_CALLS:
                getattr(self.store, _SESSION_CALLS[action])(session)
                return {"status": "completed"}

            limit = min(self.limit, request["max_objects"])
            if action == "session_prefetch":
                keys, truncated = self._session_keys(session, limit, deadline)
            else:
                pages = request["pages"]
                if not pages or not all(_PAGE.fullmatch(page) for page in pages):
                    return {"status": "failed", "code": "invalid_pages"}
                keys, truncated = self._prefix_keys(
                    pages, limit, deadline, action == "prefetch"
                )
            if not keys:
                if truncated:
                    code = "expired" if self._expired(deadline) else "budget"
                    return {"status": "deferred", "code": code}
                return {"status": "missing"}
            return self._submit(action, session, keys, truncated, deadline)
        except Exception as error:
            if str(error) == "SESSION_NOT_FOUND":
                return {"status": "missing", "code": "session_missing"}
            logger.warning("Mooncake hint failed", exc_info=True)
            return {"status": "unknown", "code": "storage_error"}

    def _submit(self, action, session, keys, truncated, deadline):
        submitted = 0
        for start in range(0, len(keys), _BATCH):
            if self._expired(deadline):
                return {
                    "status": "partial" if start else "deferred",
                    "code": "expired",
                    "submitted": submitted,
                }
            batch = keys[start : start + _BATCH]
            if action == "attach":
                results = self.store.attach_kv_session(session, batch)
                submitted += results.count(0)
            else:
                results = self.store.batch_is_exist(batch, options=self.options)
                if any(code not in (0, 1) for code in results):
                    return {"status": "unknown", "code": "lookup_failed"}
                submitted += results.count(1)
            if len(results) != len(batch):
                return {"status": "unknown", "code": "incomplete_reply"}
        # Existence probes request promotion, they do not confirm residency.
        status = "completed" if action == "attach" else "submitted"
        if not submitted:
            status = "failed" if action == "attach" else "missing"
        elif truncated or submitted != len(keys):
            status = "partial"
        return {
            "status": status,
            "submitted": submitted,
            "missing": len(keys) - submitted,
        }

    def _expired(self, deadline):
        return self.stop.is_set() or time.time_ns() // 1_000_000 >= deadline

    def _session_keys(self, session, limit, deadline):
        cursor = ""
        keys = []
        while limit > 0:
            if self._expired(deadline):
                return [], True
            page = self.store.list_kv_session_keys(session, cursor, min(limit, _BATCH))
            limit -= len(page.keys)
            for key in page.keys:
                digest = key[len(self.prefix) : len(self.prefix) + 64]
                suffix = key[len(self.prefix) + 64 :]
                if (
                    key.startswith(self.prefix)
                    and _PAGE.fullmatch(digest)
                    and suffix in self.suffixes
                ):
                    keys.append(key)
            if not page.next_cursor:
                return keys, False
            if not page.keys or page.next_cursor <= cursor:
                raise ValueError("Invalid Mooncake session cursor")
            cursor = page.next_cursor
        return keys, True

    def _prefix_keys(self, pages, limit, deadline, probe):
        # Probe all writers before choosing a common restore point. SWA and
        # recurrent state only need their trailing windows at that point.
        width = sum(len(pool["suffixes"]) for pool in self.pools)
        count = min(len(pages), limit // width)
        if not count:
            return [], True
        ends = set(range(1, count + 1))
        groups = []
        for pool in self.pools:
            suffixes = pool["suffixes"]
            keys = [
                self.prefix + digest + suffix
                for digest in pages[:count]
                for suffix in suffixes
            ]
            groups.append((keys, len(suffixes), pool["trailing_pages"]))
            if not probe:
                continue
            hits = []
            for start in range(0, len(keys), _BATCH):
                if self._expired(deadline):
                    return [], True
                hits.extend(self.store.batch_probe_key(keys[start : start + _BATCH]))
            if len(hits) != len(keys) or any(hit not in (0, 1) for hit in hits):
                raise ValueError("Invalid Mooncake probe result")
            streak = 0
            for end in range(1, count + 1):
                start = (end - 1) * len(suffixes)
                streak = streak + 1 if all(hits[start : start + len(suffixes)]) else 0
                if streak < min(end, pool["trailing_pages"] or count):
                    ends.discard(end)
            if not ends:
                return [], False
        end = max(ends)
        selected = []
        for keys, stride, window in groups:
            start = max(0, end - window) if window else 0
            selected.extend(keys[start * stride : end * stride])
        return selected, count < len(pages)
