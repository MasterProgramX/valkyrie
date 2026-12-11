// a1f23b1756077215, pixel (shaders/replace-clean, SM 6.6 100% FP32 IEEE-strict on Ada Wave32):
// Exact blue-noise triangular-PDF dithered UI/composite pixel shader (0.233 ms/f, 5 draws/f).
// Vertical Slice #5 clean FP32 port from replace-fast:
// - Removes ALL native FP16 (float16_t / 2.0h / 1.0h/255.0h), keeping full IEEE-754 FP32
//   precision for triangular-PDF dither and RGBA composite.
// - Compiled with DXC -O3 -Gis (IEEE strictness, enable_16bit = false).
// - Eliminates 32-op GCN NaN-guarded med3 saturate, WaveReadLaneFirst/IsHelperLane
//   scalarization, and legacy_mul zero guards.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3]; // ud[2].x = view table byte offset, ud[2].y = sampler heap index
};

ByteAddressBuffer t_tables : register(t252, space1);

struct PSIn
{
    float4 color : COLOR0;
    float4 tc0   : TEXCOORD0;
    float4 tc1   : TEXCOORD1;
    float2 uv    : TEXCOORD2;
    float4 pos   : SV_Position;
};

float4 main(PSIn pin) : SV_Target0
{
    uint tabBase = ud[2].x;

    // 1. Constant buffer word at table + 96 -> blue-noise slice index (0..31).
    uint cbWord = t_tables.Load(((tabBase + 96u) >> 5u) << 2u);
    bool inHeap = (cbWord & 0x80000000u) != 0u;
    uint cbSlot = inHeap ? 1u : cbWord;
    uint cbOff  = inHeap ? min(cbWord << 4u, 2147483584u) : 0u;
    ByteAddressBuffer cbBuf = ResourceDescriptorHeap[cbSlot];
    uint slice = uint(int(asfloat(cbBuf.Load(cbOff)))) & 31u;

    // 2. Blue-noise 64x64x32 Texture2DArray lookup at table + 0.
    uint noiseSlot = t_tables.Load((tabBase >> 5u) << 2u);
    Texture2DArray<float4> noiseTex = ResourceDescriptorHeap[noiseSlot];
    int2 px = int2(pin.pos.xy) & 63;
    float noise = noiseTex.Load(int4(px.x, px.y, int(slice), 0)).x;

    // 3. Main Texture2D sample at table + 32 with heap sampler (ud[2].y masked to 28 bits, clamped to 2047).
    uint mainSlot = t_tables.Load(((tabBase + 32u) >> 5u) << 2u);
    Texture2D<float4> mainTex = ResourceDescriptorHeap[mainSlot];
    SamplerState samp = SamplerDescriptorHeap[min(ud[2].y & 0x0fffffffu, 2047u)];
    float4 texel = mainTex.Sample(samp, pin.uv);

    // 4. Triangular-PDF dither in full IEEE-754 FP32 (1/255 = 0.00392156862745098).
    float d = mad(noise, 2.0f, -1.0f);
    float tri = (1.0f - sqrt(max(0.0f, 1.0f - abs(d)))) * sign(d);
    float dither = tri * (1.0f / 255.0f);

    // 5. Full FP32 scale+bias+saturate + dithered RGBA output.
    float4 c = saturate(mad(texel, pin.tc1, pin.tc0));
    float3 rgb = c.rgb + dither;
    float  a   = mad(c.a, pin.color.a, dither);
    return float4(rgb, a);
}
