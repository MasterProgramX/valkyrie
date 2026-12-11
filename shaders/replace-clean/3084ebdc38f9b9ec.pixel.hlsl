// 3084ebdc38f9b9ec, pixel (shaders/replace-clean, SM 6.6 100% FP32 IEEE-strict on Ada Wave32):
// Exact alpha-test depth-prepass pixel shader (0.592 ms/f, Top-20 PS).
// Vertical Slice #5 clean FP32 port:
// - Compiled with DXC -O3 -Gis (IEEE strictness, enable_16bit = false).
// - Eliminates GCN legacy_mul zero-guards and the dead WQM IsHelperLane + 2x QuadOp +
//   identical-branch discard diamond (no QuadReadLaneAt, no deferred discard).
// - Samples texture unconditionally before immediate alpha-test discard so hardware
//   quad derivatives remain exact.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4]; // ud[2].x = tab0, ud[2].y = tab1, ud[3].z = dyn offset
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

struct PSIn
{
    float4 pos   : SV_Position;
    float2 uv    : TEXCOORD0;
    float4 color : COLOR0;
};

static ByteAddressBuffer ResolveTableBuffer(uint tableByteOff, out uint baseOff)
{
    uint word = t_tables.Load((tableByteOff >> 5u) << 2u);
    bool inHeap = (word & 0x80000000u) != 0u;
    uint slot = inHeap ? 1u : word;
    baseOff = inHeap ? (word << 4u) : t_shifts.Load(min(word, 2097151u) << 2u);
    return ResourceDescriptorHeap[slot];
}

void main(PSIn pin)
{
    uint tab0 = ud[2].x;
    uint tab1 = ud[2].y;
    uint dynOff = ud[3].z;

    // 1. Resolve texture heap slot from tab0 + 1856 at dynOff.
    uint base0;
    ByteAddressBuffer buf0 = ResolveTableBuffer(tab0 + 1856u, base0);
    uint off0 = dynOff + base0;
    if (off0 < base0) off0 = dynOff;
    uint texSlot = buf0.Load(min(off0, 2147483584u)) & 0x07ffffffu;

    // 2. Resolve alphaScale from tab1 + 32 at offset 0.
    uint base1;
    ByteAddressBuffer buf1 = ResolveTableBuffer(tab1 + 32u, base1);
    float alphaScale = asfloat(buf1.Load(min(base1, 2147483584u)));

    // 3. Sample alpha channel with fixed heap sampler 67 (before discard).
    Texture2D<float4> tex = ResourceDescriptorHeap[texSlot];
    SamplerState samp = SamplerDescriptorHeap[67];
    float texAlpha = tex.Sample(samp, pin.uv).a;

    // 4. Resolve alphaRef from tab0 + 1024 at offset 16.
    uint base2;
    ByteAddressBuffer buf2 = ResolveTableBuffer(tab0 + 1024u, base2);
    uint off2 = 16u + base2;
    if (off2 < base2) off2 = 16u;
    float alphaRef = asfloat(buf2.Load(min(off2, 2147483584u)));

    // 5. Direct FP32 alpha-test discard without GCN legacy_mul or dead QuadOp diamond.
    float alpha = (pin.color.a * alphaScale) * 2.0f * texAlpha;
    if (alphaRef > alpha)
    {
        discard;
    }
}
