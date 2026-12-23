// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Lifecycle revisions and passive inference observations.

use super::*;

impl Actor {
    pub(super) fn identity(&self, task: Task) -> SessionIdentity {
        SessionIdentity {
            caller_id: self.config.caller_id.clone(),
            session_id: task.session_id,
            incarnation: task.incarnation,
        }
    }

    fn observe(
        &mut self,
        association: Association,
        worker: &str,
        domain: &Domain,
        at: Instant,
    ) -> Result<()> {
        let task = association.session.clone();
        let branch = association.branch_id.clone();
        let route = (task.clone(), branch.clone());
        if self
            .routes
            .get(&route)
            .is_some_and(|(_, _, last)| *last > at)
        {
            return Err("stale route".into());
        }
        self.index
            .associate_for_worker(association, Some(&domain.pool))?;
        self.last_seen.insert(task.clone(), at);
        if self.transport.select(domain, Hint::Close, worker).is_some() {
            self.memberships
                .insert((task.clone(), domain.clone()), worker.into());
        }
        let old = self
            .routes
            .insert(route, (worker.into(), domain.clone(), at));
        if old.is_some_and(|(old_url, previous, _)| old_url != worker || previous != *domain) {
            for ((owner, _), intent) in &mut self.operations {
                if owner != &task {
                    continue;
                }
                for job in &mut intent.jobs {
                    if job.branch.as_ref() == Some(&branch)
                        && ((job.worker != worker && job.action == Hint::Prefetch)
                            || job.domain != *domain)
                    {
                        job.cancel();
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn routed(&mut self, route: Route) -> Result<()> {
        let Route {
            context,
            tokens,
            original_end,
            salt,
            worker,
            observed_at: at,
            prefetch_end,
        } = route;
        let task = context.task(&self.config.caller_id);
        let domain = self.domain(&worker)?;
        let request = context.request();
        if self.config.token_orchestrator.enabled && self.index.session_revision(&task).is_none() {
            let parent = context
                .fork_parent_session_id
                .as_deref()
                .and_then(|pid| self.index.active_incarnation(&self.config.caller_id, pid));
            let _ = self.index.start_session(task.clone(), parent, 0);
            self.last_seen.insert(task.clone(), at);
        }
        self.on_route_v2(
            &task,
            &context,
            &worker,
            &domain,
            &tokens,
            salt.as_deref(),
            at,
        );
        self.observe(
            Association {
                session: task.clone(),
                session_revision: context.revision,
                branch_id: context.branch_id,
                branch_revision: context.branch_revision,
                request: Some(request.clone()),
                compatibility: domain.compatibility(salt),
                tokens,
                original_end: original_end as u64,
            },
            &worker,
            &domain,
            at,
        )?;
        let Some(end) = prefetch_end.filter(|_| at.elapsed() < self.ttl()) else {
            return Ok(());
        };
        // When TokenOrchestrator v2 is enabled and the receiver speaks v2 `prefetch_segment`,
        // avoid redundant blind legacy request-arrival prefetching under L3 congestion.
        if self.config.token_orchestrator.enabled
            && self
                .transport
                .select(&domain, Hint::PrefetchSegment, &worker)
                .is_some()
        {
            return Ok(());
        }
        let command = Request {
            worker_url: Some(worker.clone()),
            action: Some(Action::Prefetch),
            target: Some(Selector::Request {
                request_id: request.request_id.clone(),
                request_incarnation: request.incarnation.clone(),
            }),
            ..Default::default()
        };
        let fingerprint = digest(
            &serde_json::to_vec(&(&request.request_id, &request.incarnation, &worker))
                .map_err(|err| ControlError::InvalidPayload(err.to_string()))?,
        );
        if self
            .backoff
            .get(&domain)
            .is_none_or(|until| *until <= Instant::now())
        {
            self.submit(
                &(task.clone(), format!("route-{fingerprint}")),
                &command,
                fingerprint.clone(),
                Some(end),
                None,
            )?;
        }
        // An existing remote page may have been shared without another put.
        if self
            .transport
            .select(&domain, Hint::Attach, &worker)
            .is_some()
        {
            self.submit(
                &(task, format!("attach-{fingerprint}")),
                &command,
                fingerprint,
                Some(end),
                Some(Hint::Attach),
            )?;
        }
        Ok(())
    }

    pub(super) fn expire_sessions(&mut self, now: Instant) {
        self.retired.retain(|_, until| *until > now);
        let idle = Duration::from_millis(self.config.session_idle_ms);
        let expired: Vec<_> = self
            .last_seen
            .iter()
            .filter(|(_, at)| now.duration_since(**at) >= idle)
            .map(|(task, _)| task.clone())
            .collect();
        for task in expired {
            if let Ok(ended) = self.index.finish(&task, MAX_INTEGER, false) {
                self.end_sessions(&ended);
            }
        }
    }

    pub(super) fn end_sessions(&mut self, ended: &[SessionIdentity]) -> Vec<Value> {
        self.end_sessions_with_reason(ended, false)
    }

    pub(super) fn end_sessions_with_reason(
        &mut self,
        ended: &[SessionIdentity],
        early_stop: bool,
    ) -> Vec<Value> {
        self.on_sessions_ended_v2(ended, early_stop);
        let mut intents = Vec::new();
        for ((owner, id), intent) in &mut self.operations {
            if ended.contains(owner) && !intent.settled() {
                for job in &mut intent.jobs {
                    job.cancel();
                }
                intents.push(json!({"task": owner, "intent_id": id}));
            }
        }
        self.routes.retain(|(owner, _), _| !ended.contains(owner));
        for task in ended {
            self.last_seen.remove(task);
            if self.retired.len() >= self.config.limits.max_sessions {
                if let Some(oldest) = self
                    .retired
                    .iter()
                    .min_by_key(|(_, at)| *at)
                    .map(|(id, _)| id.clone())
                {
                    self.retired.remove(&oldest);
                }
            }
            self.retired
                .insert(task.clone(), Instant::now() + self.ttl());
            let mut jobs = Vec::new();
            let ttl = self.ttl();
            self.memberships.retain(|(owner, domain), worker| {
                if owner != task {
                    return true;
                }
                jobs.push(Job::queued(
                    worker.clone(),
                    domain.clone(),
                    Hint::Close,
                    ttl,
                ));
                false
            });
            if !jobs.is_empty() {
                let id = self.next_id();
                intents.push(json!({"task": task, "intent_id": id}));
                self.operations.insert(
                    (task.clone(), id),
                    Intent {
                        sequence: self.serial,
                        fingerprint: String::new(),
                        snapshot_revision: 0,
                        scopes: vec![],
                        jobs,
                        gaps: vec![],
                        expires: None,
                        automatic: true,
                    },
                );
            }
        }
        intents
    }

    pub(super) fn pool_event(&mut self, request: Request) -> Result<Value> {
        let now = Instant::now();
        match request.event.ok_or("event required")? {
            SessionEvent::SuppressL3Write => {
                let ttl_ms = request
                    .ttl_ms
                    .or_else(|| request.ttl_seconds.map(|s| (s * 1000.0).ceil() as u64))
                    .unwrap_or(self.config.token_orchestrator.max_pin_ttl_ms);
                let reason = request
                    .reason
                    .as_deref()
                    .unwrap_or("rl_step_drain_suppress_l3");
                let scope = request.scope.as_deref().unwrap_or("pool");
                self.trigger_suppress_l3_write(ttl_ms, reason, now);
                Ok(json!({
                    "state": "suppress_l3_write_applied",
                    "scope": scope,
                    "rl_step": request.rl_step,
                    "remaining_active_trajs": request.remaining_active_trajs,
                    "ttl_ms": ttl_ms.clamp(
                        self.config.token_orchestrator.min_pin_ttl_ms,
                        self.config.token_orchestrator.max_pin_ttl_ms
                    ),
                }))
            }
            SessionEvent::WeightUpdate => {
                let mut res = self.handle_weight_update_v2(request.invalidate_all);
                if let Some(obj) = res.as_object_mut() {
                    obj.insert("rl_step".into(), json!(request.rl_step));
                }
                Ok(res)
            }
            _ => Err("task required".into()),
        }
    }

    pub(super) fn event(
        &mut self,
        key: &Key,
        mut request: Request,
        fingerprint: String,
    ) -> Result<Value> {
        let event = request.event.ok_or("event required")?;
        let task = &key.0;
        let current = self.index.session_revision(task);
        let revision = request
            .revision
            .unwrap_or_else(|| current.map_or(0, |rev| rev + 1));
        let result = match event {
            SessionEvent::TaskStarted => {
                let parent = request.parent.map(|p| self.identity(p)).or_else(|| {
                    request
                        .fork_parent_session_id
                        .as_deref()
                        .and_then(|pid| self.index.active_incarnation(&self.config.caller_id, pid))
                });
                self.index.start_session(task.clone(), parent, revision)?;
                self.last_seen.insert(task.clone(), Instant::now());
                if let Some(gid) = request.group_id.as_deref() {
                    if let Some(sess) = self.v2.sessions.get_mut(&task.session_id) {
                        sess.group_id = Some(gid.to_owned());
                        if let Some(sz) = request.group_size {
                            sess.rl_group_remaining = Some(sz);
                        }
                    }
                }
                json!({"state": "active", "lifecycle": "explicit"})
            }
            SessionEvent::RequestObserved => {
                let tokens = request.input_ids.take().ok_or("input_ids required")?;
                let worker = request.worker_url.as_deref().ok_or("worker_url required")?;
                let domain = self.domain(worker)?;
                self.observe(
                    Association {
                        session: task.clone(),
                        session_revision: revision,
                        request: Some(request.request_id()?),
                        branch_id: request.branch_id.ok_or("branch_id required")?,
                        branch_revision: request
                            .branch_revision
                            .ok_or("branch_revision required")?,
                        original_end: tokens.len() as u64,
                        tokens,
                        compatibility: domain.compatibility(request.cache_salt),
                    },
                    worker,
                    &domain,
                    Instant::now(),
                )?;
                json!({"state": "associated"})
            }
            SessionEvent::RequestFinished => {
                self.index
                    .forget_request(task, &request.request_id()?, revision)?;
                let now = Instant::now();
                self.last_seen.insert(task.clone(), now);
                if self.config.token_orchestrator.enabled {
                    if let Some(sess) = self.v2.sessions.get_mut(&task.session_id) {
                        sess.waiting_since.get_or_insert(now);
                        sess.last_turn_finished_at.get_or_insert(now);
                    }
                }
                json!({"state": "request_unbound", "task_state": "active"})
            }
            SessionEvent::TaskFinished | SessionEvent::TaskCancelled => {
                let early_stop =
                    request.early_stop || request.reason.as_deref() == Some("early_stop");
                let ended = self.index.finish(task, revision, request.cascade)?;
                let mut claims = BTreeSet::new();
                for ((owner, _), intent) in &self.operations {
                    if ended.contains(owner) {
                        for job in intent.jobs.iter().filter(|job| job.live()) {
                            if let Some(claim) = &job.claim {
                                claims.insert((owner.clone(), claim.id.clone()));
                            }
                        }
                    }
                }
                let claims: Vec<_> = claims
                    .into_iter()
                    .map(|(owner, id)| json!({"task": owner, "claim_id": id}))
                    .collect();
                let intents = self.end_sessions_with_reason(&ended, early_stop);
                json!({
                    "state": "cleanup_requested",
                    "tasks": ended,
                    "claims": claims,
                    "intents": intents,
                    "quiescent": intents.is_empty()
                })
            }
            SessionEvent::Compaction => {
                let watermark = request
                    .compaction_watermark_tokens
                    .ok_or("compaction_watermark_tokens required")?;
                self.on_compaction_v2(task, watermark);
                self.last_seen.insert(task.clone(), Instant::now());
                json!({
                    "state": "compaction_recorded",
                    "compaction_watermark_tokens": watermark,
                })
            }
            SessionEvent::SuppressL3Write => {
                let ttl_ms = request
                    .ttl_ms
                    .or_else(|| request.ttl_seconds.map(|s| (s * 1000.0).ceil() as u64))
                    .unwrap_or(self.config.token_orchestrator.max_pin_ttl_ms);
                let reason = request
                    .reason
                    .as_deref()
                    .unwrap_or("rl_step_drain_suppress_l3");
                self.trigger_suppress_l3_write(ttl_ms, reason, Instant::now());
                json!({
                    "state": "suppress_l3_write_applied",
                    "ttl_ms": ttl_ms,
                })
            }
            SessionEvent::WeightUpdate => self.handle_weight_update_v2(request.invalidate_all),
            SessionEvent::Prepare
            | SessionEvent::Resume
            | SessionEvent::ToolWait
            | SessionEvent::RequestStarted => {
                if revision <= current.ok_or("task_started required")? || revision >= MAX_INTEGER {
                    return Err("stale lifecycle revision".into());
                }
                if self.config.token_orchestrator.enabled && event == SessionEvent::ToolWait {
                    if let Some(sess) = self.v2.sessions.get_mut(&task.session_id) {
                        sess.waiting_since = Some(Instant::now());
                        sess.last_turn_finished_at = Some(Instant::now());
                        if request.tool_name.is_some() {
                            sess.tool_name = request.tool_name.clone();
                        }
                        if request.ideal_tool_wait_s.is_some() {
                            sess.ideal_tool_wait_s = request.ideal_tool_wait_s;
                        }
                        if request.ideal_is_final_turn.is_some() {
                            sess.ideal_is_final_turn = request.ideal_is_final_turn;
                        }
                    }
                    // If the receiver only speaks v2 `tier_policy`/`prefetch_segment` (no #4519 `session_pin`),
                    // advance revision cleanly without failing with `no compatible session receiver`.
                    if self
                        .transport
                        .select_all_for_action(Hint::SessionPin)
                        .is_empty()
                        && !self
                            .transport
                            .select_all_for_action(Hint::TierPolicy)
                            .is_empty()
                    {
                        self.index.advance_revision(task, revision)?;
                        return Ok(json!({"state": "tool_wait_recorded"}));
                    }
                }
                let hint = match event {
                    SessionEvent::ToolWait => Some(Hint::SessionPin),
                    SessionEvent::RequestStarted => Some(Hint::Unpin),
                    _ => None,
                };
                request.action = Some(Action::Prefetch);
                if hint.is_some() {
                    request.target = Some(Selector::StoredSession)
                }
                let data = self.submit(key, &request, fingerprint, None, hint)?;
                self.index.advance_revision(task, revision)?;
                return Ok(data);
            }
        };
        if self.events.len() >= self.config.max_operations {
            if let Some(oldest) = self
                .events
                .iter()
                .min_by_key(|(_, ev)| ev.expires)
                .map(|(key, _)| key.clone())
            {
                self.events.remove(&oldest);
            }
        }
        self.events.insert(
            key.clone(),
            EventReceipt {
                fingerprint,
                data: result.clone(),
                expires: Instant::now() + self.ttl(),
            },
        );
        Ok(result)
    }
}

impl Request {
    fn request_id(&self) -> Result<RequestIdentity> {
        Ok(RequestIdentity {
            request_id: self.request_id.clone().ok_or("request_id required")?,
            incarnation: self
                .request_incarnation
                .clone()
                .ok_or("request_incarnation required")?,
        })
    }
}
