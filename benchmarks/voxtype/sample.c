// Capture-only ALSA source. Each 10 ms tick advances 160 mono PCM16 frames.
#include <alsa/pcm_external.h>
#include <stdint.h>
#include <sys/timerfd.h>

typedef struct {
    snd_pcm_ioplug_t io;
    FILE *f;
    unsigned pos;
} Clip;

static int start(snd_pcm_ioplug_t *io) {
    Clip *c = (Clip *)io;
    rewind(c->f);
    c->pos = 0;
    struct itimerspec it = {{0, 10000000}, {0, 10000000}};
    return timerfd_settime(io->poll_fd, 0, &it, 0);
}

static int stop(snd_pcm_ioplug_t *io) {
    struct itimerspec it = {0};
    return timerfd_settime(io->poll_fd, 0, &it, 0);
}

static snd_pcm_sframes_t ptr(snd_pcm_ioplug_t *io) {
    Clip *c = (Clip *)io;
    uint64_t ticks;
    if (read(io->poll_fd, &ticks, sizeof ticks) == sizeof ticks)
        c->pos += ticks * 160;
    return c->pos % io->buffer_size;
}

static snd_pcm_sframes_t xfer(snd_pcm_ioplug_t *io, const snd_pcm_channel_area_t *a,
                              snd_pcm_uframes_t off, snd_pcm_uframes_t n) {
    Clip *c = (Clip *)io;
    char *out = (char *)a->addr + off * 2;
    memset(out, 0, 2 * n);
    if (fread(out, 2, n, c->f) < n && ferror(c->f))
        return -EIO;
    return n;
}

static int done(snd_pcm_ioplug_t *io) {
    fclose(((Clip *)io)->f);
    close(io->poll_fd);
    free(io);
    return 0;
}

static const snd_pcm_ioplug_callback_t cb = {
    .start = start, .stop = stop, .pointer = ptr, .transfer = xfer, .close = done};

SND_PCM_PLUGIN_DEFINE_FUNC(sample) {
    const char *path = getenv("SAMPLE_PCM");
    if (!path || stream != SND_PCM_STREAM_CAPTURE)
        return -EINVAL;
    Clip *c = calloc(1, sizeof *c);
    if (!c)
        return -ENOMEM;
    c->f = fopen(path, "rb");
    if (!c->f) {
        free(c);
        return -EINVAL;
    }
    snd_pcm_ioplug_t *io = &c->io;
    io->version = SND_PCM_IOPLUG_VERSION;
    io->name = "sample";
    io->callback = &cb;
    io->poll_fd = timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC | TFD_NONBLOCK);
    if (io->poll_fd < 0) {
        int err = -errno;
        fclose(c->f);
        free(c);
        return err;
    }
    io->poll_events = POLLIN;
    int rc = snd_pcm_ioplug_create(io, name, stream, mode);
    if (rc < 0) {
        done(io);
        return rc;
    }
    unsigned vals[] = {SND_PCM_ACCESS_RW_INTERLEAVED, SND_PCM_FORMAT_S16_LE, 1, 16000};
    for (int i = 0; i < 4 && rc >= 0; i++)
        rc = snd_pcm_ioplug_set_param_list(io, i, 1, vals + i);
    if (rc >= 0)
        rc = snd_pcm_ioplug_set_param_minmax(io, SND_PCM_IOPLUG_HW_PERIOD_BYTES, 320, 1280);
    if (rc >= 0)
        rc = snd_pcm_ioplug_set_param_minmax(io, SND_PCM_IOPLUG_HW_PERIODS, 2, 8);
    if (rc < 0) {
        snd_pcm_ioplug_delete(io);
        return rc;
    }
    *pcmp = io->pcm;
    return 0;
}
SND_PCM_PLUGIN_SYMBOL(sample);
