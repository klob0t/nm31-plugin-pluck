/* Host unit test for Stage 2 tail_guard SPIR-V SpecId 4 detection and dispatch math.
 * Compile & run:
 *   xcrun clang -Wall -Wextra -Werror -O1 -std=c11 -o /tmp/test_tail_guard_dispatch tools/test_tail_guard_dispatch.c && /tmp/test_tail_guard_dispatch
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exact copy of plugin/nvmtl_vk.c:nvmtl_spirv_has_specid */
static uint32_t nvmtl_spirv_has_specid(const void *code, size_t words, uint32_t id)
{
    const uint32_t *w = code;
    for (size_t i = 5; i < words; ) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffff;
        if (!wc || i + wc > words) return 0;
        if (op == 71 && wc >= 4 && w[i + 2] == 1 && w[i + 3] == id) return 1;
        if (op == 54) return 0;
        i += wc;
    }
    return 0;
}

static int parse_tail_guard_env(const char *e)
{
    return !(e && *e && e[0] != '0');
}

typedef struct {
    uint32_t local[3];
    uint32_t n[3];
    uint32_t pc[12];
} dispatch_call;

typedef struct {
    dispatch_call calls[64];
    size_t count;
    uint32_t variants[16][3];
    size_t nvar;
} dispatch_log;

static void record_variant(dispatch_log *log, const uint32_t local[3])
{
    for (size_t i = 0; i < log->nvar; i++) {
        if (log->variants[i][0] == local[0] && log->variants[i][1] == local[1] && log->variants[i][2] == local[2])
            return;
    }
    assert(log->nvar < 16);
    memcpy(log->variants[log->nvar++], local, sizeof(uint32_t) * 3);
}

/* Mirrors plugin/nvmtl_vk.c:nvmtl_vk_cmd_dispatch_threads */
static void simulate_dispatch(dispatch_log *log, uint32_t tail_guard, int tg_env_on,
                              const uint32_t threads[3], const uint32_t tgIn[3], const uint32_t cap[3])
{
    memset(log, 0, sizeof *log);
    uint32_t tg[3], groups[3];
    for (int d = 0; d < 3; d++) {
        if (!tgIn[d] || !threads[d]) return;
        tg[d] = tgIn[d];
        groups[d] = (threads[d] + tg[d] - 1) / tg[d];
    }
    const int use_tail_guard = tail_guard && tg_env_on && !(threads[0] & 0x80000000u)
        && (uint64_t)groups[0] * tg[0] <= UINT32_MAX
        && (uint64_t)groups[1] * tg[1] <= UINT32_MAX
        && (uint64_t)groups[2] * tg[2] <= UINT32_MAX;
    const uint32_t mask_end = use_tail_guard ? 1u : 8u;
    for (uint32_t mask = 0; mask < mask_end; mask++) {
        uint32_t local[3], gc[3], tbase[3] = { 0, 0, 0 }, gbase[3] = { 0, 0, 0 };
        int nonempty = 1;
        if (use_tail_guard) {
            for (int d = 0; d < 3; d++) { local[d] = tg[d]; gc[d] = groups[d]; }
        } else {
            for (int d = 0; d < 3; d++) {
                uint32_t full = threads[d] / tg[d], tail = threads[d] % tg[d];
                local[d] = tg[d]; gc[d] = 0;
                if (!(mask & (1u << d))) gc[d] = full;
                else if (!tail) nonempty = 0;
                else { local[d] = tail; gc[d] = 1; tbase[d] = full * tg[d]; gbase[d] = full; }
                if (!gc[d]) nonempty = 0;
            }
            if (!nonempty) continue;
        }
        record_variant(log, local);
        for (uint32_t z = 0; z < gc[2]; z += cap[2])
        for (uint32_t y = 0; y < gc[1]; y += cap[1])
        for (uint32_t x = 0; x < gc[0]; x += cap[0]) {
            uint32_t off[3] = { x, y, z }, n[3];
            for (int d = 0; d < 3; d++) n[d] = gc[d] - off[d] < cap[d] ? gc[d] - off[d] : cap[d];
            assert(log->count < 64);
            dispatch_call *dc = &log->calls[log->count++];
            memcpy(dc->local, local, sizeof dc->local);
            memcpy(dc->n, n, sizeof dc->n);
            uint32_t pc[12] = { threads[0], threads[1], threads[2],
                                tbase[0] + off[0] * local[0], tbase[1] + off[1] * local[1], tbase[2] + off[2] * local[2],
                                gbase[0] + off[0], gbase[1] + off[1], gbase[2] + off[2],
                                groups[0], groups[1], groups[2] };
            memcpy(dc->pc, pc, sizeof pc);
        }
    }
}

static void test_spirv_specid4(void)
{
    /* Header (5 words) + OpDecorate %10 SpecId 3 + OpDecorate %11 SpecId 4 + OpFunction */
    const uint32_t spv_has4[] = {
        0x07230203u, 0x00010400u, 0, 16, 0,
        (4u << 16) | 71u, 10, 1, 3,
        (4u << 16) | 71u, 11, 1, 4,
        (5u << 16) | 54u, 1, 2, 0, 3
    };
    assert(nvmtl_spirv_has_specid(spv_has4, sizeof spv_has4 / 4, 3) == 1);
    assert(nvmtl_spirv_has_specid(spv_has4, sizeof spv_has4 / 4, 4) == 1);
    assert(nvmtl_spirv_has_specid(spv_has4, sizeof spv_has4 / 4, 5) == 0);

    /* SpecId 4 after OpFunction must be ignored */
    const uint32_t spv_after_fn[] = {
        0x07230203u, 0x00010400u, 0, 16, 0,
        (4u << 16) | 71u, 10, 1, 3,
        (5u << 16) | 54u, 1, 2, 0, 3,
        (4u << 16) | 71u, 11, 1, 4
    };
    assert(nvmtl_spirv_has_specid(spv_after_fn, sizeof spv_after_fn / 4, 3) == 1);
    assert(nvmtl_spirv_has_specid(spv_after_fn, sizeof spv_after_fn / 4, 4) == 0);
}

static void test_env_killswitch(void)
{
    assert(parse_tail_guard_env(NULL) == 1);
    assert(parse_tail_guard_env("") == 1);
    assert(parse_tail_guard_env("0") == 1);
    assert(parse_tail_guard_env("1") == 0);
    assert(parse_tail_guard_env("yes") == 0);
}

static void test_dispatch_cases(void)
{
    dispatch_log log;
    const uint32_t big_cap[3] = { 65535, 65535, 65535 };

    /* 1. 1D non-multiple with tail_guard: single 64-wide variant covering 2 groups */
    const uint32_t t1[3] = { 100, 1, 1 }, tg1[3] = { 64, 1, 1 };
    simulate_dispatch(&log, 1, 1, t1, tg1, big_cap);
    assert(log.nvar == 1 && log.variants[0][0] == 64 && log.variants[0][1] == 1 && log.variants[0][2] == 1);
    assert(log.count == 1 && log.calls[0].n[0] == 2 && log.calls[0].pc[0] == 100 && log.calls[0].pc[3] == 0 && log.calls[0].pc[9] == 2);

    /* 2. Same grid with NVMTL_NO_TAIL_GUARD=1: falls back to 2 variants (64 + 36) */
    simulate_dispatch(&log, 1, 0, t1, tg1, big_cap);
    assert(log.nvar == 2 && log.count == 2);
    assert(log.calls[0].local[0] == 64 && log.calls[0].n[0] == 1 && log.calls[0].pc[3] == 0);
    assert(log.calls[1].local[0] == 36 && log.calls[1].n[0] == 1 && log.calls[1].pc[3] == 64 && log.calls[1].pc[6] == 1);

    /* 3. 3D non-multiple: 1 variant vs 8 octants */
    const uint32_t t3[3] = { 130, 17, 5 }, tg3[3] = { 64, 8, 4 };
    simulate_dispatch(&log, 1, 1, t3, tg3, big_cap);
    assert(log.nvar == 1 && log.count == 1);
    assert(log.calls[0].local[0] == 64 && log.calls[0].local[1] == 8 && log.calls[0].local[2] == 4);
    assert(log.calls[0].n[0] == 3 && log.calls[0].n[1] == 3 && log.calls[0].n[2] == 2);
    simulate_dispatch(&log, 0, 1, t3, tg3, big_cap);
    assert(log.nvar == 8 && log.count == 8);

    /* 4. Chunking across cap with tail_guard: tbase & gbase advance cleanly */
    const uint32_t t_ch[3] = { 130, 10, 1 }, tg_ch[3] = { 64, 4, 1 }, cap_ch[3] = { 2, 2, 1 };
    simulate_dispatch(&log, 1, 1, t_ch, tg_ch, cap_ch);
    /* groups = {3, 3, 1} -> chunks: x in {0 (n=2), 2 (n=1)}, y in {0 (n=2), 2 (n=1)} => 4 dispatches */
    assert(log.nvar == 1 && log.count == 4);
    assert(log.calls[0].pc[3] == 0 && log.calls[0].pc[4] == 0 && log.calls[0].n[0] == 2 && log.calls[0].n[1] == 2);
    assert(log.calls[1].pc[3] == 128 && log.calls[1].pc[4] == 0 && log.calls[1].n[0] == 1 && log.calls[1].n[1] == 2 && log.calls[1].pc[6] == 2);
    assert(log.calls[2].pc[3] == 0 && log.calls[2].pc[4] == 8 && log.calls[2].n[0] == 2 && log.calls[2].n[1] == 1 && log.calls[2].pc[7] == 2);
    assert(log.calls[3].pc[3] == 128 && log.calls[3].pc[4] == 8 && log.calls[3].n[0] == 1 && log.calls[3].n[1] == 1 && log.calls[3].pc[6] == 2 && log.calls[3].pc[7] == 2);
    for (size_t i = 0; i < log.count; i++) {
        assert(log.calls[i].pc[0] == 130 && log.calls[i].pc[1] == 10 && log.calls[i].pc[2] == 1);
        assert(log.calls[i].pc[9] == 3 && log.calls[i].pc[10] == 3 && log.calls[i].pc[11] == 1);
    }

    /* 5. Indirect sentinel bit 31 in threads[0] disables tail_guard */
    const uint32_t huge_cap[3] = { 0x7fffffffu, 0x7fffffffu, 65535 };
    const uint32_t t_ind[3] = { 0x80000041u, 1, 1 };
    simulate_dispatch(&log, 1, 1, t_ind, tg1, huge_cap);
    assert(log.nvar == 2 && log.count == 2); /* fell back to mask=0..7 split */

    /* 6. Boundary check: threads[0]=0x7fffffff fits, while groups[1]*tg[1] > UINT32_MAX disables tail_guard */
    const uint32_t t_max_direct[3] = { 0x7fffffffu, 1, 1 };
    simulate_dispatch(&log, 1, 1, t_max_direct, tg1, huge_cap);
    assert(log.nvar == 1 && log.count == 1 && log.calls[0].n[0] == 0x02000000u);
    assert(!((uint64_t)0x04000000u * 64u <= UINT32_MAX));
}

int main(void)
{
    test_spirv_specid4();
    test_env_killswitch();
    test_dispatch_cases();
    puts("test_tail_guard_dispatch: ALL PASS");
    return 0;
}
