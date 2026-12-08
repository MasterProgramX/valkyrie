// 456f02b52910aabc, pixel (shaders/replace-fast, SM 6.6 + native FP16 on Ada Wave32):
// Fullscreen DoF bicubic gather/upsample (#2 in GPU Top 20, 2.344 ms/f, 1 draw/f).
// Compared against larp-shader's output (8,927 B DXIL, 989 .ll lines, 33 rawBufferLoad,
// 88 fcmp oeq legacy-mul guards, 24 UMin clamps):
// - Eliminates all hardcoded descriptor heap constants (606783 / 999999) using dynamic
//   UserData bindings (ud[2].z = heap_view_slot, ud[2].w = view_heap_limit) via .interface.
// - Preserves static `slot_views` via `slot-views keep` (keeps BYTES_IN_HEAP without EVERY_ENTRY).
// - Coalesces `srv0` (Load3) and deduplicates `cbv1` loads across branches.
// - Removes legacy zero-mul/min/max select guards while keeping depth/range/finite guards intact.
// - Samples `tex2` into `float16_t4` and performs bicubic color blending in native FP16 (`hfma`).
// Note: Depth math and texture UVs stay in full 32-bit `float` to preserve spatial precision.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3]; // ud[2].x = tabA, ud[2].y = tabB, ud[2].z = heap_view_slot, ud[2].w = view_heap_limit
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);

uint table_word(uint byte_off)
{
    return t_tables.Load((byte_off >> 5u) << 2u);
}

uint table_slot(uint byte_off)
{
    return min(table_word(byte_off), ud[2].w);
}

void table_cbv(uint byte_off, out ByteAddressBuffer buf, out uint base)
{
    uint w = table_word(byte_off);
    bool hi = (w >> 31u) != 0u;
    base = hi ? (w << 4u) : 0u;
    uint slot = hi ? ud[2].z : min(w, ud[2].w);
    buf = ResourceDescriptorHeap[slot];
}

void table_raw_srv(uint byte_off, out ByteAddressBuffer buf, out uint base)
{
    uint w = table_word(byte_off);
    bool hi = (w >> 31u) != 0u;
    uint slot = hi ? ud[2].z : min(w, ud[2].w);
    base = hi ? (w << 4u) : t_shifts.Load(slot << 2u);
    buf = ResourceDescriptorHeap[slot];
}

struct PSIn
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PSIn pin) : SV_Target0
{
    uint tabA = ud[2].x;
    uint tabB = ud[2].y;

    Texture2D<float4> tex0 = ResourceDescriptorHeap[table_slot(tabB + 96u)];
    float s0_x = tex0.SampleLevel(s0, pin.uv, 0.0f).x;
    float depth_m1 = s0_x - 1.0f;

    ByteAddressBuffer srv0;
    uint base0;
    table_raw_srv(tabB, srv0, base0);
    float3 x4812 = asfloat(srv0.Load3(base0 + 4u));
    float x4 = x4812.x;
    float x8 = x4812.y;
    float x12 = x4812.z;

    ByteAddressBuffer cbv1;
    uint base1;
    table_cbv(tabB + 192u, cbv1, base1);
    float c1_160z = asfloat(cbv1.Load(base1 + 168u));

    float v_365 = 0.0f;
    bool has_range = (x4 < x12);
    float2 c1_144 = float2(0.0f, 0.0f);
    float c1_176y = 0.0f;
    float c1_208w = 0.0f;
    uint c1_224z = 0u;

    if (has_range)
    {
        Texture2D<float4> tex1 = ResourceDescriptorHeap[table_slot(tabB + 160u)];
        float s1_x = tex1.SampleLevel(s1, pin.uv, 0.0f).x;

        float4 c1_0 = asfloat(cbv1.Load4(base1));
        c1_224z = cbv1.Load(base1 + 232u);
        c1_144 = asfloat(cbv1.Load2(base1 + 144u));

        float d = c1_0.z / (c1_0.w + (1.0f - s1_x));
        float4 c1_80 = asfloat(cbv1.Load4(base1 + 80u));

        float v_353 = 0.0f;
        if (c1_224z != 0u)
        {
            if (c1_80.y > d)
            {
                float t = saturate((d - c1_80.x) / (c1_80.y - c1_80.x));
                v_353 = c1_144.x * mad(t * t, mad(-2.0f, t, 3.0f), -1.0f);
            }
            else if (c1_80.z < d)
            {
                float t = saturate((d - c1_80.z) / (c1_80.w - c1_80.z));
                v_353 = c1_144.y * (t * t) * mad(-2.0f, t, 3.0f);
            }
        }
        else
        {
            c1_208w = asfloat(cbv1.Load(base1 + 220u));
            c1_176y = asfloat(cbv1.Load(base1 + 180u));
            float d1000 = 1000.0f * d;
            float g237 = clamp((x8 * c1_160z) * ((d1000 - x12) / d1000) * (x4 / (x12 - x4)), -1.0f, 1.0f);
            float acc = c1_176y * (c1_208w * g237) * 0.5f;

            if (!(c1_144.x <= 0.0f && c1_144.y <= 0.0f))
            {
                if (c1_80.y > d)
                {
                    float t = saturate((d - c1_80.x) / (c1_80.y - c1_80.x));
                    acc = min(acc, c1_144.x * mad(t * t, mad(-2.0f, t, 3.0f), -1.0f));
                }
                else if (c1_80.z < d)
                {
                    float t = saturate((d - c1_80.z) / (c1_80.w - c1_80.z));
                    acc = max(acc, c1_144.y * (t * t) * mad(-2.0f, t, 3.0f));
                }
            }
            v_353 = acc;
        }
        v_365 = clamp(v_353, -23.0f, 23.0f);
    }

    float min_d = min(depth_m1, abs(v_365));
    float alpha = saturate(2.0f * saturate(abs(min_d) - 0.5f));

    float3 rgb = float3(0.0f, 0.0f, 0.0f);
    [branch]
    if (alpha > 0.0f)
    {
        float v_457 = 0.0f;
        if (has_range)
        {
            float inner;
            if (c1_224z != 0u)
            {
                inner = c1_144.y;
            }
            else
            {
                float g431 = clamp(c1_160z * ((x4 * x8) / (x12 - x4)), -1.0f, 1.0f);
                inner = c1_176y * (c1_208w * g431 * 0.5f);
            }
            v_457 = clamp(inner, -23.0f, 23.0f);
        }

        ByteAddressBuffer cbv2;
        uint base2;
        table_cbv(tabB + 224u, cbv2, base2);
        float4 c2_0 = asfloat(cbv2.Load4(base2));
        float2 c2_16zw = asfloat(cbv2.Load2(base2 + 24u));
        uint2 c2_32zw = cbv2.Load2(base2 + 40u);

        float16_t fade = (float16_t)saturate((abs(v_457) - 8.0f) * asfloat(0x3d888889u));

        ByteAddressBuffer cbA_c0;
        uint baseA;
        table_raw_srv(tabA + 192u, cbA_c0, baseA);
        uint slice = cbA_c0.Load(baseA + 1520u);

        int iy = int(float(c2_32zw.y) * pin.uv.y);
        int ix = int(float(c2_32zw.x) * pin.uv.x);
        uint idx = ((uint(iy) << 7u) & 16256u) | (uint(ix) & 127u) | ((slice << 14u) & 114688u);

        Buffer<float4> buf_idx = ResourceDescriptorHeap[table_slot(tabA + 256u)];
        uint packed = asuint(buf_idx.Load(min(idx, 134217727u)).x);

        float c1_240w = asfloat(cbv1.Load(base1 + 252u));
        float sc = c1_240w * (float)fade;
        float2 sc_xy = c2_16zw * sc;

        float2 unpacked = float2(float(packed & 255u), float((packed >> 8u) & 255u)) + 0.5f;
        float2 off = mad(0.00390625f, unpacked, -0.5f);
        float2 uv = mad(sc_xy, off, pin.uv);

        float2 fl = floor(mad(uv, c2_0.zw, -0.5f));
        float2 f = mad(c2_0.zw, uv, -0.5f - fl);
        float2 om = 1.0f - f;
        float2 f2 = f * f;
        float2 f3 = f2 * f;
        float2 om3 = (om * om) * om;

        float p16 = asfloat(0x3e2aaaabu);
        float m16 = asfloat(0xbe2aaaabu);

        float2 w_mid = mad(3.0f, f3, mad(-6.0f, f2, 4.0f));
        float2 w_0_base = mad(m16, om3, 1.0f);
        float2 w0 = mad(m16, w_mid, w_0_base);
        float2 w1 = p16 * (om3 + w_mid);
        float2 w1_num = p16 * w_mid;
        float2 w3 = p16 * f3;

        float2 u0 = c2_0.xy * mad(w1_num, 1.0f / w1, fl - 0.5f);
        float2 u1 = c2_0.xy * mad(w3, 1.0f / w0, fl + 1.5f);

        Texture2D<float16_t4> tex2 = ResourceDescriptorHeap[table_slot(tabB + 64u)];
        float16_t3 c00 = tex2.SampleLevel(s2, float2(u0.x, u0.y), 0.0f).xyz;
        float16_t3 c01 = tex2.SampleLevel(s2, float2(u0.x, u1.y), 0.0f).xyz;
        float16_t3 c10 = tex2.SampleLevel(s2, float2(u1.x, u0.y), 0.0f).xyz;
        float16_t3 c11 = tex2.SampleLevel(s2, float2(u1.x, u1.y), 0.0f).xyz;

        float16_t wx0 = (float16_t)w0.x;
        float16_t wx1 = (float16_t)w1.x;
        float16_t wy0 = (float16_t)w0.y;
        float16_t wy1 = (float16_t)w1.y;

        float16_t3 col0 = mad(c10, wx0, c00 * wx1);
        float16_t3 col1 = mad(c11, wx0, c01 * wx1);
        rgb = (float3)mad(col1, wy0, col0 * wy1);
    }

    return float4(rgb, alpha);
}
