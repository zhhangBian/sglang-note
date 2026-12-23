#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

/*
 * Experiment isolation only: LD_PRELOAD helper that calls POSIX_FADV_DONTNEED
 * on .bucket file reads under TOKENCAKE_SSD_CACHE_DISCARD_ROOT to measure cold
 * NVMe SSD reads without Linux page-cache inflation.
 *
 * Allowed root prefixes are matched against TOKENCAKE_SSD_ALLOWED_PREFIX
 * (comma-separated, optional) or safe built-in defaults.
 */
static pthread_once_t initialized = PTHREAD_ONCE_INIT;
static ssize_t (*next_pread)(int, void *, size_t, off_t);
static ssize_t (*next_pread64)(int, void *, size_t, off64_t);
static ssize_t (*next_preadv)(int, const struct iovec *, int, off_t);
static ssize_t (*next_preadv64)(int, const struct iovec *, int, off64_t);
static char root_buf[4096];
static const char *root;
static size_t root_length;
static long page_size;
static _Atomic uint64_t reads, bytes, failures;

static int is_allowed_prefix(const char *p) {
    const char *env_allowed = getenv("TOKENCAKE_SSD_ALLOWED_PREFIX");
    if (env_allowed && env_allowed[0] != '\0') {
        const char *cur = env_allowed;
        while (*cur) {
            const char *comma = strchr(cur, ',');
            size_t len = comma ? (size_t)(comma - cur) : strlen(cur);
            if (len > 0 && strncmp(p, cur, len) == 0)
                return 1;
            if (!comma) break;
            cur = comma + 1;
        }
        return 0;
    }
    const char *defaults[] = {
        "/data/",
        "/tmp/tokencache_ssd_tmp_",
    };
    size_t n = sizeof(defaults) / sizeof(defaults[0]);
    for (size_t i = 0; i < n; i++) {
        if (strncmp(p, defaults[i], strlen(defaults[i])) == 0)
            return 1;
    }
    return 0;
}

static void initialize(void) {
    next_pread = dlsym(RTLD_NEXT, "pread");
    next_pread64 = dlsym(RTLD_NEXT, "pread64");
    next_preadv = dlsym(RTLD_NEXT, "preadv");
    next_preadv64 = dlsym(RTLD_NEXT, "preadv64");
    const char *env_root = getenv("TOKENCAKE_SSD_CACHE_DISCARD_ROOT");
    if (env_root && is_allowed_prefix(env_root) &&
        !strstr(env_root, "/../") && !strstr(env_root, "/./")) {
        size_t len = strlen(env_root);
        while (len > 1 && env_root[len - 1] == '/') len--;
        if (len > 0 && len < sizeof(root_buf)) {
            memcpy(root_buf, env_root, len);
            root_buf[len] = '\0';
            root = root_buf;
            root_length = len;
        }
    }
    page_size = sysconf(_SC_PAGESIZE);
}

static void discard(int fd, off64_t offset, ssize_t size) {
    int saved_errno = errno;
    char name[64], path[4096];
    struct stat info;
    if (!root || page_size <= 0 || offset < 0 || size <= 0 ||
        offset > INT64_MAX - size - page_size)
        goto done;
    snprintf(name, sizeof(name), "/proc/self/fd/%d", fd);
    ssize_t length = readlink(name, path, sizeof(path) - 1);
    if (length <= (ssize_t)root_length || length >= (ssize_t)sizeof(path) - 1)
        goto done;
    path[length] = 0;
    if (strncmp(path, root, root_length) || path[root_length] != '/' ||
        length < 7 || strcmp(path + length - 7, ".bucket") ||
        fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_uid != geteuid())
        goto done;
    off64_t start = offset / page_size * page_size;
    off64_t end = (offset + size + page_size - 1) / page_size * page_size;
    atomic_fetch_add(&reads, 1);
    atomic_fetch_add(&bytes, (uint64_t)size);
    if (posix_fadvise(fd, start, end - start, POSIX_FADV_DONTNEED))
        atomic_fetch_add(&failures, 1);
done:
    errno = saved_errno;
}

ssize_t pread(int fd, void *buffer, size_t count, off_t offset) {
    pthread_once(&initialized, initialize);
    if (!next_pread) { errno = ENOSYS; return -1; }
    ssize_t result = next_pread(fd, buffer, count, offset);
    discard(fd, offset, result);
    return result;
}

ssize_t pread64(int fd, void *buffer, size_t count, off64_t offset) {
    pthread_once(&initialized, initialize);
    if (!next_pread64) { errno = ENOSYS; return -1; }
    ssize_t result = next_pread64(fd, buffer, count, offset);
    discard(fd, offset, result);
    return result;
}

ssize_t preadv(int fd, const struct iovec *buffers, int count, off_t offset) {
    pthread_once(&initialized, initialize);
    if (!next_preadv) { errno = ENOSYS; return -1; }
    ssize_t result = next_preadv(fd, buffers, count, offset);
    discard(fd, offset, result);
    return result;
}

ssize_t preadv64(int fd, const struct iovec *buffers, int count, off64_t offset) {
    pthread_once(&initialized, initialize);
    if (!next_preadv64) { errno = ENOSYS; return -1; }
    ssize_t result = next_preadv64(fd, buffers, count, offset);
    discard(fd, offset, result);
    return result;
}

__attribute__((destructor)) static void report(void) {
    if (atomic_load(&reads))
        fprintf(stderr, "TOKENCAKE_BUCKET_DISCARD pid=%d reads=%llu bytes=%llu failures=%llu\n",
                getpid(), (unsigned long long)atomic_load(&reads),
                (unsigned long long)atomic_load(&bytes),
                (unsigned long long)atomic_load(&failures));
}
