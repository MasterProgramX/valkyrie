// 6539386abadf88c7, pixel (shaders/replace-clean, SM 6.6 100% FP32 IEEE-strict, -O3 -Gis):
// Top #1 G-Buffer pixel shader (2.35-3.08 ms/f; twin of 64ea0f3428db6a24 #4 1.81-2.01 ms/f).
// Decompiled 1:1 from 6539386abadf88c7.pixel.dxil via dxil-spirv + spirv-cross and cleaned:
// - 100% IEEE-754 FP32 (zero half/min16float/float16_t, zero -enable-16bit-types, compiled with -Gis).
// - Preserves all 3 unconditional Texture2D.Sample() calls BEFORE discard so hardware quad
//   derivatives and SamplerState.MipLODBias remain 100% bit-exact (no SampleGrad bug).
// - Eliminates 128 legacy_mul fcmp-oeq guards, hoists volume buffer table lookup out of the
//   cutout loop, coalesces 20 scalar loads/iter into 5x Load4, replaces duplicated QuadBroadcast
//   blocks with hardware ddx_coarse/ddy_coarse (zero QuadReadLaneAt), and removes dead EXEC
//   selects + 3 duplicate discards.
// - Twin diff vs 64ea0f3428db6a24: camera offset tab1+384 (vs 320), jitter offset tab1+224 (vs 192).

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4]; // ud[2].xyz = tab0/tab1/tab2, ud[2].w = heap_view_slot, ud[3].z = dynOff, ud[3].w = view_heap_limit
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

struct PSIn
{
    float4 pos         : SV_Position;
    float4 tc0         : TEXCOORD0;
    float3 tc1         : TEXCOORD1;
    float  color3      : COLOR3;
    float3 tc11        : TEXCOORD11;
    float3 tc2         : TEXCOORD2;
    float3 tc3         : TEXCOORD3;
    float3 tc4         : TEXCOORD4;
    nointerpolation uint tc5 : TEXCOORD5;
    bool   isFrontFace : SV_IsFrontFace;
    float4 color1      : COLOR1;
    float4 tc6         : TEXCOORD6;
    float3 bary        : SV_Barycentrics;
};

struct PSOut
{
    float4 rt0 : SV_Target0;
    float3 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

static uint TableWord(uint byteOff)
{
    return t_tables.Load((byteOff >> 5u) << 2u);
}

static ByteAddressBuffer ResolveTableBuffer(uint byteOff, out uint baseOff)
{
    uint w = TableWord(byteOff);
    bool hi = (w >> 31u) != 0u;
    uint slot = hi ? ud[2].w : min(w, ud[3].w);
    baseOff = hi ? (w << 4u) : t_shifts.Load(min(w, 2097151u) << 2u);
    return ResourceDescriptorHeap[slot];
}

static ByteAddressBuffer ResolveTableBufferNoShift(uint byteOff, out uint baseOff)
{
    uint w = TableWord(byteOff);
    bool hi = (w >> 31u) != 0u;
    uint slot = hi ? ud[2].w : min(w, ud[3].w);
    baseOff = hi ? (w << 4u) : 0u;
    return ResourceDescriptorHeap[slot];
}

static uint SafeAdd(uint a, uint baseOff)
{
    uint s = a + baseOff;
    return min((s < baseOff) ? a : s, 2147483584u);
}

PSOut main(PSIn pin)
{
    uint tab0   = ud[2].x;
    uint tab1   = ud[2].y;
    uint tab2   = ud[2].z;
    uint dynOff = ud[3].z;

    // 1. Resolve texture index buffer (tab0 + 2752) and sample all 3 textures unconditionally
    //    using Sample() so hardware quad derivatives and MipLODBias stay 100% exact.
    uint baseTex;
    ByteAddressBuffer bufTex = ResolveTableBuffer(tab0 + 2752u, baseTex);
    uint slot0 = min(bufTex.Load(SafeAdd(dynOff,      baseTex)) & 0x07ffffffu, ud[3].w);
    uint slot1 = min(bufTex.Load(SafeAdd(dynOff + 4u, baseTex)) & 0x07ffffffu, ud[3].w);
    uint slot2 = min(bufTex.Load(SafeAdd(dynOff + 8u, baseTex)) & 0x07ffffffu, ud[3].w);

    Texture2D<float4> albedoTex = ResourceDescriptorHeap[slot0];
    Texture2D<float4> rmaTex    = ResourceDescriptorHeap[slot1];
    Texture2D<float4> normTex   = ResourceDescriptorHeap[slot2];

    SamplerState samp82 = SamplerDescriptorHeap[82];
    SamplerState samp75 = SamplerDescriptorHeap[75];
    SamplerState samp67 = SamplerDescriptorHeap[67];

    float2 uv = pin.tc0.xy;
    float4 albedo = albedoTex.Sample(samp82, uv);
    float4 normS  = normTex.Sample(samp75, uv);
    float4 rmaS   = rmaTex.Sample(samp67, uv);

    // 2. Material parameters (tab2, no shift) & grazing-angle cutout test.
    uint baseMat;
    ByteAddressBuffer bufMat = ResolveTableBufferNoShift(tab2, baseMat);
    float2 mat160 = asfloat(bufMat.Load2(min(baseMat + 160u, 2147483584u)));
    float  grazExp = mat160.x;
    float  grazMax = mat160.y;
    float4 mat144  = asfloat(bufMat.Load4(min(baseMat + 144u, 2147483584u)));
    float  grazBias = mat144.w;

    // Capture quad derivatives of tc11 unconditionally before any branch.
    float3 dPosX = ddx_coarse(pin.tc11);
    float3 dPosY = ddy_coarse(pin.tc11);

    bool alive = true;
    if (grazExp != 0.0f || grazBias != 0.0f)
    {
        float3 gN = cross(dPosX, dPosY);
        float gLenSq = dot(gN, gN);
        gN = (gLenSq > 0.0f) ? (gN * rsqrt(gLenSq)) : float3(0.0f, 0.0f, 0.0f);
        float gLenSq2 = dot(gN, gN);
        gN = (gLenSq2 > 0.0f) ? (gN * rsqrt(gLenSq2)) : float3(0.0f, 0.0f, 0.0f);
        float vLenSq = dot(pin.tc11, pin.tc11);
        float3 vDir = (vLenSq > 0.0f) ? (pin.tc11 * rsqrt(vLenSq)) : float3(0.0f, 0.0f, 0.0f);
        float ndv = abs(dot(-vDir, gN));
        // Guard grazExp == 0.0f so 0.0 * log2(0.0) never produces NaN under -Gis.
        float fres = (grazExp != 0.0f) ? (1.0f - exp2(grazExp * log2(ndv))) : 0.0f;
        float thresh = min(grazMax, grazBias + fres);
        if (thresh > saturate(albedo.a))
        {
            alive = false;
        }
    }

    // 3. Optional 3D voxel cutout / damage volume mask.
    uint baseInst;
    ByteAddressBuffer bufInst = ResolveTableBuffer(tab1 + 96u, baseInst);
    uint instRec = bufInst.Load(SafeAdd(20u, baseInst)) * 48u + 36u;

    uint baseObjIdx;
    ByteAddressBuffer bufObjIdx = ResolveTableBuffer(tab0 + 2848u, baseObjIdx);
    uint volEntry = (bufObjIdx.Load(SafeAdd(instRec, baseObjIdx)) & 65535u) * 76u;

    uint baseCfg;
    ByteAddressBuffer bufCfg = ResolveTableBuffer(tab0 + 288u, baseCfg);
    uint cfgFlags = bufCfg.Load(SafeAdd(40u, baseCfg));

    uint baseVolList;
    ByteAddressBuffer bufVolList = ResolveTableBuffer(tab0 + 800u, baseVolList);
    uint volEntryFlags = bufVolList.Load(SafeAdd(volEntry + 72u, baseVolList));

    float volAlpha = 1.0f;
    if ((cfgFlags & 1u) != 0u && (volEntryFlags & 16u) == 0u)
    {
        uint baseCam;
        ByteAddressBuffer bufCam = ResolveTableBufferNoShift(tab1 + 384u, baseCam);
        float3 camPos = asfloat(bufCam.Load3(min(baseCam + 192u, 2147483584u)));
        float3 relPos = pin.tc4 - camPos;

        uint volCount = bufVolList.Load(SafeAdd(volEntry, baseVolList));
        if (volCount > 0u)
        {
            // Hoisted out of the loop: resolves volume array buffer once.
            uint baseVols;
            ByteAddressBuffer bufVols = ResolveTableBuffer(tab0 + 2272u, baseVols);
            float margin = max(asfloat(bufCfg.Load(SafeAdd(32u, baseCfg))), 0.0f);

            bool   hitFound = false;
            uint   hitMaskBase = 0xffffffffu;
            uint3  hitDims = uint3(0u, 0u, 0u);
            float3 hitCoord = float3(0.0f, 0.0f, 0.0f);
            float  hitDist = 0.0f;

            uint maxIter = min(volCount, 128u);
            [loop]
            for (uint i = 0u; i < maxIter; ++i)
            {
                uint volIdx = bufVolList.Load(SafeAdd(volEntry + 4u + (i << 2u), baseVolList));
                uint vOff = volIdx * 84u;

                // Coalesced 5x Load4 (20 dwords) replacing 20 scalar loads.
                uint4  r0 = bufVols.Load4(SafeAdd(vOff,       baseVols));
                float4 r1 = asfloat(bufVols.Load4(SafeAdd(vOff + 16u, baseVols)));
                float4 r2 = asfloat(bufVols.Load4(SafeAdd(vOff + 32u, baseVols)));
                uint4  r3 = bufVols.Load4(SafeAdd(vOff + 48u, baseVols));
                float4 r4 = asfloat(bufVols.Load4(SafeAdd(vOff + 64u, baseVols)));

                uint   bitmaskBase = r0.x;
                float3 col0 = asfloat(r0.yzw);
                float3 col1 = r1.yzw;
                float3 col2 = r2.yzw;
                float3 origin = float3(r1.x, r2.x, asfloat(r3.x));
                uint   dimsPacked = r3.y;
                float3 bmin = float3(asfloat(r3.zw), r4.x);
                float3 bmax = r4.yzw;

                uint3 dims = uint3(dimsPacked & 1023u, (dimsPacked >> 10u) & 1023u, (dimsPacked >> 20u) & 1023u);
                float3 fDims = float3(dims);
                float3 cellSize = (bmax - bmin) / fDims;

                float3 d = relPos - origin;
                float3 localPos = (col0 * d.x + col1 * d.y + col2 * d.z) - bmin;
                float3 gCoord = localPos / cellSize;

                float dist;
                if (all(gCoord >= 0.0f) && all(gCoord < fDims))
                {
                    float3 edge = min(fDims - gCoord, gCoord) * cellSize;
                    dist = -min(min(edge.x, edge.y), edge.z);
                }
                else
                {
                    float3 clamped = clamp(gCoord, 0.0f, fDims);
                    float3 delta = (gCoord - clamped) * cellSize;
                    dist = length(delta);
                }

                if (dist <= margin && bitmaskBase != 0xffffffffu)
                {
                    hitFound = true;
                    hitMaskBase = bitmaskBase;
                    hitDims = dims;
                    hitCoord = gCoord;
                    hitDist = dist;
                    break;
                }
            }

            if (hitFound && hitDist <= 0.0f)
            {
                float filterExp = asfloat(bufCfg.Load(SafeAdd(12u, baseCfg)));
                int3 baseCell = int3(floor(hitCoord));
                float3 centerOff = 0.5f - hitCoord;
                float totalW = 0.0f;
                float hitW = 0.0f;

                [unroll]
                for (int dx = -1; dx <= 1; ++dx)
                {
                    int cx = baseCell.x + dx;
                    bool okX = (uint(cx) < hitDims.x);
                    float fx = centerOff.x + float(cx);
                    float fx2 = fx * fx;

                    [unroll]
                    for (int dy = -1; dy <= 1; ++dy)
                    {
                        int cy = baseCell.y + dy;
                        bool okY = (uint(cy) < hitDims.y);
                        float fy = centerOff.y + float(cy);
                        float fxy2 = mad(fy, fy, fx2);

                        [unroll]
                        for (int dz = -1; dz <= 1; ++dz)
                        {
                            int cz = baseCell.z + dz;
                            bool okZ = (uint(cz) < hitDims.z);
                            float fz = centerOff.z + float(cz);
                            float r = sqrt(mad(fz, fz, fxy2)) - 1.5f;
                            float w = exp2(filterExp * log2(saturate(-0.6666666865f * r)));
                            totalW += w;

                            if (okX && okY && okZ && ((cx | cy | cz) >= 0))
                            {
                                uint bitIdx = ((uint(cz) * hitDims.y + uint(cy)) * hitDims.x) + uint(cx);
                                uint byteAddr = ((bitIdx >> 3u) & 0x1ffffffcu) + hitMaskBase;
                                uint maskWord = bufTex.Load(SafeAdd(byteAddr, baseTex));
                                if ((maskWord & (1u << (bitIdx & 31u))) != 0u)
                                {
                                    hitW += w;
                                }
                            }
                        }
                    }
                }
                volAlpha = 1.0f - (hitW / totalW);
            }
        }
    }

    // 4. TBN normal mapping & Specular AA (hardware ddx_coarse/ddy_coarse, zero QuadReadLaneAt).
    float2 mat32  = asfloat(bufMat.Load2(min(baseMat + 32u,  2147483584u)));
    float4 mat128 = asfloat(bufMat.Load4(min(baseMat + 128u, 2147483584u)));
    float  bumpScale = mat128.y;

    float2 nmXY = mad(normS.xy, 2.0f, -1.0f);
    float  nmZ  = sqrt(max(1e-4f, 1.0f - dot(nmXY, nmXY)));
    float2 scaledNm = (bumpScale != 1.0f) ? (nmXY * bumpScale) : nmXY;
    float3 faceN = pin.isFrontFace ? pin.tc1 : -pin.tc1;
    float3 worldN = normalize(faceN * nmZ + pin.tc2 * scaledNm.x + pin.tc3 * scaledNm.y);

    float3 dnx = ddx_coarse(worldN);
    float3 dny = ddy_coarse(worldN);

    uint baseFrame;
    ByteAddressBuffer bufFrame = ResolveTableBuffer(tab0 + 1760u, baseFrame);
    float specScale = asfloat(bufFrame.Load(SafeAdd(1568u, baseFrame)));
    float specVar = (dot(dnx, dnx) + dot(dny, dny)) * 0.1591549367f * (specScale + 1.0f);
    float specAA = sqrt(min(0.18f, specVar));

    // 5. Roughness grazing Fresnel (pow 10), albedo tint & motion vector.
    float3 viewDir = normalize(pin.tc4);
    float ndv = saturate(1.0f + dot(worldN, viewDir));
    float ndv2 = ndv * ndv;
    float ndv4 = ndv2 * ndv2;
    float ndv10 = (ndv4 * ndv4) * ndv2;
    float rough = mad(ndv10, rmaS.y * mat128.z, rmaS.y) + specAA;

    float lum = dot(albedo.rgb, float3(0.2125f, 0.7154f, 0.0721f));
    float tintWeight = mat32.x * (rmaS.w * pin.color1.w);
    float3 outAlbedo = lerp(albedo.rgb, pin.color1.rgb * (mat32.y * lum), tintWeight);

    uint baseJitter;
    ByteAddressBuffer bufJitter = ResolveTableBuffer(tab1 + 224u, baseJitter);
    float2 jitter = asfloat(bufJitter.Load2(SafeAdd(68u, baseJitter)));
    float2 motion = mad(jitter, 0.5f, (pin.tc6.xy / pin.tc6.w) - pin.pos.xy);

    float fadeVal = volAlpha * pin.color3;
    uint  ditherStep = uint(int(10.0f * uv.y));

    if ((volEntryFlags & 2u) == 0u && asuint(mat144.z) != 0u)
    {
        float2 df = asfloat(bufFrame.Load2(SafeAdd(1512u, baseFrame)));
        // Exact D3D12 SV_Position.w (clip.w), NOT 1.0/pos.w (matches DXIL %3 - %1518).
        float distFade = saturate((pin.pos.w - df.x) * df.y);
        float distFade3 = distFade * distFade * distFade;
        motion *= distFade3;
        fadeVal *= distFade;
        ditherStep = uint(int(distFade3 * float(int(ditherStep))));
    }

    // 6. IGN dither alpha-test & single clean discard (zero QuadOp / dead selects).
    uint baseAlpha;
    ByteAddressBuffer bufAlpha = ResolveTableBuffer(tab0 + 1600u, baseAlpha);
    float a608 = asfloat(bufAlpha.Load(SafeAdd(608u, baseAlpha)));
    float a620 = asfloat(bufAlpha.Load(SafeAdd(620u, baseAlpha)));

    uint baseFlag;
    ByteAddressBuffer bufFlag = ResolveTableBuffer(tab1 + 32u, baseFlag);
    uint fadeMode = bufFlag.Load(SafeAdd(32u, baseFlag));

    uint frameCnt = bufFrame.Load(SafeAdd(1520u, baseFrame));
    float ignIdx = float((frameCnt + ((ditherStep << 4u) | 9u)) & 63u);
    float2 ignPos = mad(5.58823776f, ignIdx, pin.pos.xy);
    float ign0 = min(frac(dot(ignPos, float2(0.06711056f, 0.00583715f))), asfloat(0x3f7fffffu));
    float ign  = min(frac(52.9829178f * ign0), asfloat(0x3f7fffffu));

    float alphaBase = saturate((mat128.w * albedo.a) * a620);
    float invFade = 1.0f - fadeVal;
    float fadeFactor = (fadeMode != 0u) ? (a608 * invFade) : mad(-a608, invFade, 1.0f);
    float finalAlpha = alphaBase * fadeFactor;

    if (!alive || (ign > finalAlpha))
    {
        discard;
    }

    // 7. Octahedral normal encode & G-Buffer outputs.
    float invL1 = 1.0f / (abs(worldN.x) + abs(worldN.y) + abs(worldN.z));
    float2 oct = worldN.xy * invL1;
    float wrap = saturate(-worldN.z * invL1);
    oct.x += (oct.x >= 0.0f) ? wrap : -wrap;
    oct.y += (oct.y >= 0.0f) ? wrap : -wrap;

    PSOut o;
    o.rt0 = float4(outAlbedo, 1.0f - saturate(rough));
    o.rt1 = float3(mad(oct, 0.5f, 0.5f), 1.0f - rmaS.x);
    o.rt2 = motion;
    return o;
}
