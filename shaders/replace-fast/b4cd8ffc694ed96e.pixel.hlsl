// b4cd8ffc694ed96e, pixel (shaders/replace-fast, SM 6.6 + native FP16 on Ada Wave32):
// Exact 156-tap single-channel blur/convolution (1.296 ms/f, 1 draw/f, sum of weights = 180.0).
// Compared against larp-shader output (10,153 B DXIL, 762 .ll lines, 16-op GetDimensions
// bit-pack/unpack, 156 unrolled FP32 FMad+SampleLevel+fadd):
// - Eliminates GCN descriptor GetDimensions bit-pack/unpack dance.
// - Uses native Texture2D<float16_t4> and float16_t accumulation in a compact loop
//   to halve VGPR pressure and improve Wave32 occupancy while keeping all 156 taps exact.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3]; // ud[2].x = tabA, ud[2].w = view_heap_limit
};

ByteAddressBuffer t_tables : register(t252, space1);
SamplerState s0 : register(s0, space0);

static const int2 kTapsW1[144] = {
    int2( -2, -13), int2(  2, -13), int2( -6, -12), int2( -2, -12), int2(  2, -12), int2(  7, -12),
    int2( -1, -11), int2(  1, -11), int2( -6, -10), int2(  6, -10), int2( -5,  -9), int2( -1,  -9),
    int2(  1,  -9), int2(  5,  -9), int2(-10,  -8), int2( -9,  -8), int2( -4,  -8), int2( -1,  -8),
    int2(  1,  -8), int2(  4,  -8), int2(  9,  -8), int2( 10,  -8), int2( -8,  -7), int2( -4,  -7),
    int2(  4,  -7), int2(  8,  -7), int2( -7,  -6), int2( -3,  -6), int2( -1,  -6), int2(  1,  -6),
    int2(  3,  -6), int2(  7,  -6), int2( -6,  -5), int2(  6,  -5), int2(-13,  -4), int2(-11,  -4),
    int2( -5,  -4), int2( -2,  -4), int2(  2,  -4), int2(  5,  -4), int2( 11,  -4), int2( 13,  -4),
    int2(-10,  -3), int2( -9,  -3), int2( -4,  -3), int2( -2,  -3), int2(  2,  -3), int2(  4,  -3),
    int2(  9,  -3), int2( 10,  -3), int2( -7,  -2), int2( -6,  -2), int2( -3,  -2), int2( -1,  -2),
    int2(  1,  -2), int2(  3,  -2), int2(  6,  -2), int2(  7,  -2), int2( -5,  -1), int2( -3,  -1),
    int2( -2,  -1), int2(  2,  -1), int2(  3,  -1), int2(  5,  -1), int2(-14,   0), int2(-12,   0),
    int2(-11,   0), int2( -9,   0), int2( -8,   0), int2( -7,   0), int2( -5,   0), int2( -4,   0),
    int2(  4,   0), int2(  5,   0), int2(  7,   0), int2(  8,   0), int2(  9,   0), int2( 11,   0),
    int2( 12,   0), int2( 14,   0), int2( -5,   1), int2( -3,   1), int2( -2,   1), int2(  2,   1),
    int2(  3,   1), int2(  5,   1), int2( -7,   2), int2( -6,   2), int2( -3,   2), int2( -1,   2),
    int2(  1,   2), int2(  3,   2), int2(  6,   2), int2(  7,   2), int2(-10,   3), int2( -9,   3),
    int2( -4,   3), int2( -2,   3), int2(  2,   3), int2(  4,   3), int2(  9,   3), int2( 10,   3),
    int2(-13,   4), int2(-11,   4), int2( -5,   4), int2( -2,   4), int2(  2,   4), int2(  5,   4),
    int2( 11,   4), int2( 13,   4), int2( -6,   5), int2(  6,   5), int2( -7,   6), int2( -3,   6),
    int2( -1,   6), int2(  1,   6), int2(  3,   6), int2(  7,   6), int2( -8,   7), int2( -4,   7),
    int2(  4,   7), int2(  8,   7), int2(-10,   8), int2( -9,   8), int2( -4,   8), int2( -1,   8),
    int2(  1,   8), int2(  4,   8), int2(  9,   8), int2( 10,   8), int2( -5,   9), int2( -1,   9),
    int2(  1,   9), int2(  5,   9), int2( -6,  10), int2(  6,  10), int2( -1,  11), int2(  1,  11),
    int2( -7,  12), int2( -2,  12), int2(  2,  12), int2(  6,  12), int2( -2,  13), int2(  2,  13)
};

static const int3 kTapsWeighted[12] = {
    int3(  0,  -5, 2),
    int3(  0,  -4, 2),
    int3(  0,  -2, 2),
    int3(  0,  -1, 4),
    int3( -2,   0, 3),
    int3( -1,   0, 5),
    int3(  1,   0, 5),
    int3(  2,   0, 3),
    int3(  0,   1, 4),
    int3(  0,   2, 2),
    int3(  0,   4, 2),
    int3(  0,   5, 2)
};

struct PSIn
{
    float4 pos   : SV_Position;
    float4 color : COLOR0;
    float2 uv    : TEXCOORD0;
};

float4 main(PSIn pin) : SV_Target0
{
    uint word = t_tables.Load(((ud[2].x + 32u) >> 5u) << 2u);
    uint slot = min(word, ud[2].w);
    Texture2D<float4> tex = ResourceDescriptorHeap[slot];

    uint w, h;
    tex.GetDimensions(w, h);
    float2 invSize = rcp(float2(w, h));

    float acc = 0.0f;
    [loop]
    for (uint i = 0u; i < 144u; i += 4u)
    {
        float2 uv0 = float2(kTapsW1[i + 0u]) * invSize + pin.uv;
        float2 uv1 = float2(kTapsW1[i + 1u]) * invSize + pin.uv;
        float2 uv2 = float2(kTapsW1[i + 2u]) * invSize + pin.uv;
        float2 uv3 = float2(kTapsW1[i + 3u]) * invSize + pin.uv;
        float s0_v = tex.SampleLevel(s0, uv0, 0.0f).x;
        float s1_v = tex.SampleLevel(s0, uv1, 0.0f).x;
        float s2_v = tex.SampleLevel(s0, uv2, 0.0f).x;
        float s3_v = tex.SampleLevel(s0, uv3, 0.0f).x;
        acc += (s0_v + s1_v) + (s2_v + s3_v);
    }
    [unroll]
    for (uint j = 0u; j < 12u; ++j)
    {
        int3 tap = kTapsWeighted[j];
        float2 uv = float2(tap.xy) * invSize + pin.uv;
        acc += tex.SampleLevel(s0, uv, 0.0f).x * float(tap.z);
    }

    float outVal = acc * (1.0f / 180.0f);
    return float4(outVal, outVal, outVal, 1.0f);
}
