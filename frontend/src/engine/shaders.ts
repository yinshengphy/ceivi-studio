// ============================================================================
// Ceivi Studio (曦微影像) — WebGL2 GLSL ES 3.00 Shader Suite
// Coordinate convention:
//   - All textures uploaded with UNPACK_FLIP_Y_WEBGL = false (v=0 is TOP, v=1 is BOTTOM).
//   - All intermediate FBO passes preserve v=0 -> FBO row 0 (NDC y=-1).
//   - Only the final Screen Output pass flips NDC y (v=0 -> NDC y=+1 = screen top).
//   - Every fragment shader uses <= 13 texture units (safe for WebGL2 min 16 & SwiftShader).
// ============================================================================

export const QUAD_FBO_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos;
  gl_Position = vec4(aPos.x * 2.0 - 1.0, aPos.y * 2.0 - 1.0, 0.0, 1.0);
}
`;

export const LIQUIFY_FBO_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aDstPos;
layout(location = 1) in vec2 aSrcUv;
out vec2 vUv;
out vec2 vScreenUv;
void main() {
  vUv = aSrcUv;
  vScreenUv = aDstPos;
  gl_Position = vec4(aDstPos.x * 2.0 - 1.0, aDstPos.y * 2.0 - 1.0, 0.0, 1.0);
}
`;

export const SCREEN_OUTPUT_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos;
  gl_Position = vec4(aPos.x * 2.0 - 1.0, 1.0 - aPos.y * 2.0, 0.0, 1.0);
}
`;

// ----------------------------------------------------------------------------
// PASS 1: AI Deltas + Multi-Face Overrides + Pure-GPU Skin Retouching & Tone
// ----------------------------------------------------------------------------
export const PASS1_FRAG = `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uBaseTex;          // unit 0
uniform sampler2D uMaskA;            // unit 1: R=person, G=faceSkin, B=skin, A=hair
uniform sampler2D uMaskB;            // unit 2: R=clothes, G=background, B=eyes, A=lips
uniform sampler2D uMaskC;            // unit 3: R=undereye, G=nasolabial, B=forehead, A=neck
uniform sampler2D uEraseMask;        // unit 4: user B-brush protection
uniform sampler2D uNeutralGrayDelta; // unit 5: 128 neutral-gray soft-light map
uniform sampler2D uBlemishDelta;     // unit 6: full-strength RGB blemish repaired
uniform sampler2D uWrinkleDelta;     // unit 7: full-strength RGB wrinkle repaired
uniform sampler2D uClothDelta;       // unit 8: full-strength RGB dewrinkled clothes
uniform sampler2D uPureBgDelta;      // unit 9: full-strength RGB pure-bg cleaned
uniform sampler2D uEnhanceDelta;     // unit 10: full-strength RGB enhanced/denoised
uniform sampler2D uInpaintTex;       // unit 11: full-strength RGB AI inpaint result
uniform sampler2D uInpaintMask;      // unit 12: optional inpaint mask

uniform vec2 uTexelSize;
uniform vec4 uDeltaLod; // mip LOD matching each 1024px AI map: x=blemish, y=wrinkle, z=cloth, w=pureBg

// Asset availability flags (0.0 or 1.0)
uniform float uHasMasks;
uniform float uHasWrinkleMasks;
uniform float uHasEraseMask;
uniform float uHasNeutralGrayDelta;
uniform float uHasBlemishDelta;
uniform float uHasWrinkleDelta;
uniform float uHasClothDelta;
uniform float uHasPureBgDelta;
uniform float uHasEnhanceDelta;
uniform float uHasInpaint;
uniform float uHasInpaintMask;

// Global portrait parameters (normalized: 0..1 or -1..1 for warmth)
uniform vec4 uGlobalBlemA; // acne, oilShine, darkCircles, nasolabial
uniform vec4 uGlobalBlemB; // foreheadLines, crowsFeet, neckLines, neutralGray
uniform vec4 uGlobalSkinA; // smooth, skin3D, texturePreserve, toneUnify
uniform vec4 uGlobalSkinB; // whiten, clarity, rosy, warmth

// Up to 4 per-face parameter overrides
uniform int uNumFaceOverrides;
uniform vec4 uFaceRect[4];  // cx, cy, rx, ry
uniform vec4 uFaceBlemA[4];
uniform vec4 uFaceBlemB[4];
uniform vec4 uFaceSkinA[4];
uniform vec4 uFaceSkinB[4];

// Clothing, Pure BG, Enhance
uniform vec4 uSceneParams; // x=dewrinkle, y=clothTextureProtect, z=pureBgClean, w=aiDenoise
uniform float uEnhanceDetail;

float getLuma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 blendSoftLight(vec3 base, vec3 blend) {
  vec3 r1 = 2.0 * base * blend + base * base * (1.0 - 2.0 * blend);
  vec3 r2 = sqrt(max(base, vec3(0.0))) * (2.0 * blend - 1.0) + 2.0 * base * (1.0 - blend);
  return mix(r1, r2, step(vec3(0.5), blend));
}

// High-frequency-preserving residual synthesis for lower-resolution AI maps (e.g. 1024px -> 4K/6K):
// Samples uBaseTex at the matching mip LOD so untouched pixels have zero offset (100% native sharpness!),
// while localized repaired regions apply smooth low/mid-frequency corrections without blurring surrounding pores.
vec3 applyScaleMatchedDelta(
  vec3 curCol,
  vec3 deltaLow,
  float lod,
  float weight,
  float keepHighFreq
) {
  vec3 baseLow = textureLod(uBaseTex, vUv, max(lod, 0.0)).rgb;
  vec3 repairOffset = deltaLow - baseLow;
  vec3 nativeHF = curCol - baseLow;
  float changeMag = length(repairOffset);
  float lesionGate = smoothstep(0.045, 0.18, changeMag);
  float hfRetention = mix(1.0, mix(0.35, 0.85, keepHighFreq), lesionGate);
  vec3 repaired = clamp(baseLow + repairOffset + nativeHF * hfRetention, 0.0, 1.0);
  return mix(curCol, repaired, clamp(weight, 0.0, 1.0));
}

// Smooth YCbCr skin detector fallback (used when AI semantic masks are not yet loaded)
float detectSkinFallback(vec3 rgb) {
  float y  =  0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b;
  float cb = -0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b + 0.5;
  float cr =  0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b + 0.5;
  float wY  = smoothstep(0.10, 0.24, y) * (1.0 - smoothstep(0.92, 0.99, y));
  float wCb = smoothstep(0.28, 0.35, cb) * (1.0 - smoothstep(0.50, 0.56, cb));
  float wCr = smoothstep(0.50, 0.54, cr) * (1.0 - smoothstep(0.69, 0.75, cr));
  return clamp(wY * wCb * wCr, 0.0, 1.0);
}

// Fast 9-tap edge-preserving bilateral blur at radius scale
vec3 bilateralBlur(sampler2D tex, vec2 uv, vec3 centerCol, float radiusPx, float rangeSigma) {
  vec2 d = uTexelSize * radiusPx;
  vec2 offsets[8] = vec2[8](
    vec2( 1.0,  0.0), vec2(-1.0,  0.0),
    vec2( 0.0,  1.0), vec2( 0.0, -1.0),
    vec2( 0.707,  0.707), vec2(-0.707,  0.707),
    vec2( 0.707, -0.707), vec2(-0.707, -0.707)
  );
  vec3 sum = centerCol;
  float wSum = 1.0;
  float invSig2 = 1.0 / max(2.0 * rangeSigma * rangeSigma, 1e-4);
  for (int i = 0; i < 8; i++) {
    vec3 s = texture(tex, uv + offsets[i] * d).rgb;
    vec3 diff = s - centerCol;
    float dist2 = dot(diff, diff);
    float w = exp(-dist2 * invSig2);
    sum += s * w;
    wSum += w;
  }
  return sum / wSum;
}

void main() {
  vec3 orig = texture(uBaseTex, vUv).rgb;
  vec3 col = orig;

  // Erase brush protection (works for both transparent-bg strokes and black-bg grayscale masks)
  float eraseVal = 0.0;
  if (uHasEraseMask > 0.5) {
    vec4 eSample = texture(uEraseMask, vUv);
    eraseVal = max(eSample.r, max(eSample.g, eSample.b)) * eSample.a;
  }
  float protect = clamp(1.0 - eraseVal, 0.0, 1.0);

  // 1. AI Inpaint Result (single-pass effective alpha, respects erase brush — 0 drift outside mask!)
  float inpBlend = 0.0;
  if (uHasInpaint > 0.5) {
    vec3 inp = texture(uInpaintTex, vUv).rgb;
    float inpW = 1.0;
    if (uHasInpaintMask > 0.5) {
      vec4 m = texture(uInpaintMask, vUv);
      inpW = max(m.r, max(m.g, m.b)) * m.a;
    }
    inpBlend = protect * inpW;
    if (inpBlend > 0.0039) {
      col = mix(col, inp, inpBlend);
    }
  }

  // Semantic masks (with smooth YCbCr skin fallback before AI analysis returns)
  vec4 maskA = uHasMasks > 0.5 ? texture(uMaskA, vUv) : vec4(0.0);
  vec4 maskB = uHasMasks > 0.5 ? texture(uMaskB, vUv) : vec4(0.0);
  vec4 maskC = uHasMasks > 0.5 ? texture(uMaskC, vUv) : vec4(0.0);

  float skinFallback = detectSkinFallback(col);
  float faceSkinM = uHasMasks > 0.5 ? max(maskA.g, maskA.b * 0.35) : skinFallback;
  float allSkinM  = uHasMasks > 0.5 ? max(maskA.g, maskA.b) : skinFallback;
  // Protect eyes and lips from skin smoothing/whitening
  float featureExclude = uHasMasks > 0.5 ? clamp(1.0 - max(maskB.b, maskB.a) * 0.9, 0.0, 1.0) : 1.0;
  float cleanSkinM = allSkinM * featureExclude;
  float clothesM = maskB.r;
  float bgM = uHasMasks > 0.5 ? max(maskB.g, 1.0 - maskA.r) : 0.0;

  // Resolve per-face overrides if any
  vec4 blemA = uGlobalBlemA;
  vec4 blemB = uGlobalBlemB;
  vec4 skinA = uGlobalSkinA;
  vec4 skinB = uGlobalSkinB;

  if (uNumFaceOverrides > 0) {
    for (int i = 0; i < 4; i++) {
      if (i >= uNumFaceOverrides) break;
      vec4 fr = uFaceRect[i];
      vec2 rel = (vUv - fr.xy) / max(fr.zw, vec2(0.01));
      float d = length(rel);
      float w = smoothstep(1.15, 0.45, d);
      blemA = mix(blemA, uFaceBlemA[i], w);
      blemB = mix(blemB, uFaceBlemB[i], w);
      skinA = mix(skinA, uFaceSkinA[i], w);
      skinB = mix(skinB, uFaceSkinB[i], w);
    }
  }

  float acne = blemA.x;
  float oilShine = blemA.y;
  float darkCircles = blemA.z;
  float nasolabial = blemA.w;
  float foreheadLines = blemB.x;
  float crowsFeet = blemB.y;
  float neckLines = blemB.z;
  float neutralGray = blemB.w;

  float smoothAmt = skinA.x;
  float skin3D = skinA.y;
  float texturePreserve = skinA.z;
  float toneUnify = skinA.w;
  float whiten = skinB.x;
  float skinClarity = skinB.y;
  float rosy = skinB.z;
  float skinWarmth = skinB.w;

  float dewrinkle = uSceneParams.x;
  float clothTexProtect = uSceneParams.y;
  float pureBgClean = uSceneParams.z;
  float aiDenoise = uSceneParams.w;

  // Compute bilateral buffers lazily only when needed
  bool needBilateral =
    smoothAmt > 0.005 ||
    (neutralGray > 0.005 && uHasNeutralGrayDelta < 0.5) ||
    (acne > 0.005 && uHasBlemishDelta < 0.5) ||
    oilShine > 0.005 ||
    skin3D > 0.005 ||
    (dewrinkle > 0.005 && uHasClothDelta < 0.5) ||
    (pureBgClean > 0.005 && uHasPureBgDelta < 0.5) ||
    aiDenoise > 0.005 ||
    uEnhanceDetail > 0.005;

  // P0 Fix: baseOrig is col (native full-res orig everywhere outside inpaint mask!)
  vec3 baseOrig = col;
  vec3 fineBlur = col;
  vec3 medBlur = col;
  if (needBilateral) {
    // Resolution-adaptive radius so 1024px previews and 6000px full-res exports keep identical skin-scale filtering
    float longEdgePx = 1.0 / max(min(uTexelSize.x, uTexelSize.y), 1e-6);
    float resScale = clamp(longEdgePx / 2048.0, 0.55, 2.5);
    float fineR = 1.6 * resScale;
    float medR = 5.0 * resScale;
    if (inpBlend > 0.01) {
      fineBlur = bilateralBlur(uInpaintTex, vUv, baseOrig, fineR, 0.065);
      medBlur  = bilateralBlur(uInpaintTex, vUv, baseOrig, medR, 0.105);
    } else {
      fineBlur = bilateralBlur(uBaseTex, vUv, baseOrig, fineR, 0.065);
      medBlur  = bilateralBlur(uBaseTex, vUv, baseOrig, medR, 0.105);
    }
  }

  // 2. Blemish Removal (scale-matched residual delta — preserves 100% native 4K/6K pores & sharpness!)
  float blemishAmt = clamp(max(acne, oilShine * 0.85) + min(acne, oilShine) * 0.25, 0.0, 1.0);
  if (blemishAmt > 0.005) {
    if (uHasBlemishDelta > 0.5) {
      vec3 blemishCol = texture(uBlemishDelta, vUv).rgb;
      float bW = blemishAmt * clamp(cleanSkinM * 1.15, 0.0, 1.0) * protect;
      col = applyScaleMatchedDelta(col, blemishCol, uDeltaLod.x, bW, texturePreserve);
    } else if (acne > 0.005) {
      // Pure GPU local blemish suppression (targets high-frequency dark/red micro-spots on skin)
      vec3 spotDiff = medBlur - col;
      float spotMask = smoothstep(0.02, 0.11, max(spotDiff.g, spotDiff.b));
      vec3 spotFixed = mix(col, medBlur, spotMask * 0.85 + 0.15);
      col = mix(col, spotFixed, acne * cleanSkinM * protect);
    }
    // Oil-shine specular attenuation on skin highlights
    if (oilShine > 0.005) {
      float lum = getLuma(col);
      float shineMask = smoothstep(0.68, 0.94, lum);
      vec3 matteTarget = mix(medBlur * 0.92, col * 0.86, 0.35);
      col = mix(col, matteTarget, oilShine * shineMask * cleanSkinM * 0.72 * protect);
    }
  }

  // 3. Wrinkle / Crease Removal (scale-matched residual delta weighted by sub-region masks)
  float maxWrinkle = max(max(darkCircles, nasolabial), max(foreheadLines, max(crowsFeet, neckLines)));
  if (maxWrinkle > 0.005) {
    float regionW = 0.0;
    if (uHasWrinkleMasks > 0.5) {
      regionW = max(regionW, maskC.r * darkCircles);
      regionW = max(regionW, maskC.g * nasolabial);
      regionW = max(regionW, maskC.b * foreheadLines);
      regionW = max(regionW, maskC.a * neckLines);
      // Crows feet sits near outer eyes / upper cheek (combine undereye + outer faceSkin)
      float crowsM = clamp(maskC.r * 0.85 + maskA.g * 0.25, 0.0, 1.0) * featureExclude;
      regionW = max(regionW, crowsM * crowsFeet);
    } else {
      regionW = cleanSkinM * maxWrinkle * 0.55;
    }

    if (uHasWrinkleDelta > 0.5) {
      vec3 wrinkleCol = texture(uWrinkleDelta, vUv).rgb;
      col = applyScaleMatchedDelta(col, wrinkleCol, uDeltaLod.y, clamp(regionW, 0.0, 1.0) * protect, texturePreserve);
    } else {
      // Pure GPU crease softening & dark-circle subtle lift
      vec3 lifted = mix(col, medBlur, 0.65) + vec3(0.055, 0.048, 0.042) * darkCircles;
      col = mix(col, clamp(lifted, 0.0, 1.0), clamp(regionW * 0.75, 0.0, 1.0) * protect);
    }
  }

  // 4. Neutral Gray Pegtop Soft-Light Skin Retouching (RetouchNet-Commercial ONNX — preserves 100% real pores!)
  if (neutralGray > 0.005) {
    if (uHasNeutralGrayDelta > 0.5) {
      vec3 ng = texture(uNeutralGrayDelta, vUv).rgb;
      // Exact Pegtop Soft-Light equation: (1 - 2*G)*B^2 + 2*G*B
      vec3 soft = clamp((1.0 - 2.0 * ng) * col * col + 2.0 * ng * col, 0.0, 1.0);
      col = mix(col, soft, neutralGray * protect);
    } else {
      // Pure GPU 2-scale frequency separation fallback (smooth blotches, preserve pores)
      vec3 highFreq = baseOrig - fineBlur;
      vec3 equalized = mix(fineBlur, medBlur, 0.58) + highFreq * mix(0.68, 1.0, texturePreserve);
      col = mix(col, clamp(equalized, 0.0, 1.0), neutralGray * cleanSkinM * 0.65 * protect);
    }
  }

  // 5. GPU Pore-Preserving Frequency-Separation Skin Smoothing (evens blotches without erasing pores or neural repairs!)
  if (smoothAmt > 0.005) {
    vec3 microPores = baseOrig - fineBlur;
    vec3 midBlotch = fineBlur - medBlur;
    float blotchRemove = 1.0 - mix(0.28, 0.72, texturePreserve);
    float microAtten = mix(0.22, 0.0, texturePreserve);
    // Keep bright cheek highlights crisp instead of melting specular pores into wax
    float hiKeep = mix(0.45, 1.0, smoothstep(0.95, 0.66, getLuma(col)));
    vec3 smoothed = clamp(col - midBlotch * blotchRemove - microPores * microAtten, 0.0, 1.0);
    col = mix(col, smoothed, smoothAmt * cleanSkinM * 0.52 * hiKeep * protect);
  }

  // 6. Skin Tone Adjustments (highlight-protected porcelain lift — preserves 3D cheek/nose shading!)
  if (
    toneUnify > 0.005 ||
    whiten > 0.005 ||
    skinClarity > 0.005 ||
    rosy > 0.005 ||
    abs(skinWarmth) > 0.005 ||
    skin3D > 0.005
  ) {
    vec3 sCol = col;
    float sMask = cleanSkinM * protect;

    // Tone Unify: pull uneven skin chroma toward natural healthy peach-beige balance
    if (toneUnify > 0.005) {
      float lum = getLuma(sCol);
      vec3 idealSkin = vec3(
        clamp(lum * 1.11 + 0.024, 0.0, 1.0),
        clamp(lum * 0.99 + 0.004, 0.0, 1.0),
        clamp(lum * 0.89 - 0.010, 0.0, 1.0)
      );
      sCol = mix(sCol, idealSkin, toneUnify * 0.24);
    }

    // Whiten: highlight-protected porcelain lift (early shoulder roll-off prevents blown-out sunlit cheeks!)
    if (whiten > 0.005) {
      float lum = getLuma(sCol);
      float hiProtect = smoothstep(0.88, 0.34, lum) * smoothstep(0.03, 0.22, lum);
      float lift = whiten * 0.135 * hiProtect;
      sCol += vec3(lift * 0.95, lift * 1.00, lift * 1.08);
      float newLum = getLuma(sCol);
      // Gentle olive/yellow cast neutralization while keeping warm healthy flesh tone
      sCol = mix(sCol, vec3(newLum), whiten * 0.065 * hiProtect);
    }

    // Clarity: gentle translucent midtone airiness with strict highlight roll-off
    if (skinClarity > 0.005) {
      float lum = getLuma(sCol);
      float midW = 4.0 * lum * (1.0 - lum) * smoothstep(0.94, 0.44, lum);
      sCol += vec3(0.042, 0.042, 0.046) * skinClarity * midW;
    }

    // Rosy: healthy subtle pink blush glow
    if (rosy > 0.005) {
      float lum = getLuma(sCol);
      float midW = smoothstep(0.15, 0.55, lum) * (1.0 - smoothstep(0.84, 0.98, lum));
      sCol += vec3(0.052, -0.010, 0.012) * rosy * midW;
    }

    // Skin Warmth (-1 cool porcelain .. +1 warm honey)
    if (abs(skinWarmth) > 0.005) {
      sCol.r += skinWarmth * 0.062;
      sCol.g += skinWarmth * 0.014;
      sCol.b -= skinWarmth * 0.070;
    }

    // Skin 3D Sculpting: enhances natural facial volume highlights & micro-contour
    if (skin3D > 0.005) {
      float lum = getLuma(sCol);
      float blurLum = getLuma(medBlur);
      float sculpt = (lum - 0.52) * 0.18 + (lum - blurLum) * 0.30;
      sCol *= (1.0 + sculpt * skin3D);
    }

    col = mix(col, clamp(sCol, 0.0, 1.0), sMask);
  }

  // 7. AI Clothing Dewrinkle (scale-matched residual delta preserving native weave/print sharpness)
  if (dewrinkle > 0.005) {
    float cMask = (uHasMasks > 0.5 ? clothesM : (1.0 - allSkinM) * 0.45) * protect;
    if (uHasClothDelta > 0.5) {
      vec3 clothCol = texture(uClothDelta, vUv).rgb;
      col = applyScaleMatchedDelta(col, clothCol, uDeltaLod.z, dewrinkle * cMask, clothTexProtect);
    } else {
      vec3 fabricHF = col - fineBlur;
      vec3 smoothCloth = clamp(medBlur + fabricHF * (0.25 + clothTexProtect * 0.65), 0.0, 1.0);
      col = mix(col, smoothCloth, dewrinkle * cMask * 0.78);
    }
  }

  // 8. AI Pure Studio Background Clean (scale-matched residual delta)
  if (pureBgClean > 0.005) {
    float bMask = bgM * protect;
    if (uHasPureBgDelta > 0.5) {
      vec3 bgClean = texture(uPureBgDelta, vUv).rgb;
      col = applyScaleMatchedDelta(col, bgClean, uDeltaLod.w, pureBgClean * bMask, 0.25);
    } else {
      col = mix(col, medBlur, pureBgClean * bMask * 0.8);
    }
  }

  // 9. AI Denoise & Detail Enhance
  if (aiDenoise > 0.005 || uEnhanceDetail > 0.005) {
    if (uHasEnhanceDelta > 0.5) {
      vec3 enhCol = texture(uEnhanceDelta, vUv).rgb;
      float w = clamp(max(aiDenoise, uEnhanceDetail), 0.0, 1.0);
      col = mix(col, enhCol, w * protect);
    } else {
      if (aiDenoise > 0.005) {
        col = mix(col, fineBlur, aiDenoise * 0.62 * protect);
      }
      if (uEnhanceDetail > 0.005) {
        vec3 detail = col - fineBlur;
        col = clamp(col + detail * uEnhanceDetail * 0.95 * protect, 0.0, 1.0);
      }
    }
  }

  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// ----------------------------------------------------------------------------
// PASS 2: Makeup + Eyes/Teeth + Hair Gloss Optical Blending
// ----------------------------------------------------------------------------
export const PASS2_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uInputTex;       // unit 0: Pass 1 output
uniform sampler2D uMakeupColorTex; // unit 1: RGBA pigment overlay
uniform sampler2D uMakeupLightTex; // unit 2: R=highlight/gloss/catchlight, G=eyeBright, B=sclera/teeth
uniform sampler2D uMaskA;          // unit 3: R=person, G=faceSkin, B=skin, A=hair
uniform sampler2D uMaskB;          // unit 4: R=clothes, G=bg, B=eyes, A=lips
uniform sampler2D uTeethMask;      // unit 5: teeth semantic mask
uniform sampler2D uEraseMask;      // unit 6: user erase protection

uniform float uHasMakeup;
uniform float uHasMasks;
uniform float uHasTeethMask;
uniform float uHasEraseMask;
uniform float uHairGloss;       // 0..1
uniform float uGlobalEyeBright; // 0..1 fallback with eyes mask
uniform float uGlobalTeeth;     // 0..1 fallback with teeth mask

float getLuma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 blendSoftLight(vec3 base, vec3 blend) {
  vec3 r1 = 2.0 * base * blend + base * base * (1.0 - 2.0 * blend);
  vec3 r2 = sqrt(max(base, vec3(0.0))) * (2.0 * blend - 1.0) + 2.0 * base * (1.0 - blend);
  return mix(r1, r2, step(vec3(0.5), blend));
}

void main() {
  vec3 col = texture(uInputTex, vUv).rgb;

  float eraseVal = 0.0;
  if (uHasEraseMask > 0.5) {
    vec4 es = texture(uEraseMask, vUv);
    eraseVal = max(es.r, max(es.g, es.b)) * es.a;
  }
  float protect = clamp(1.0 - eraseVal, 0.0, 1.0);

  if (uHasMakeup > 0.5) {
    // 1. Pigment Layer (Lipstick, Blush, Contour, Eyeshadow, Eyeliner, Eyebrow, Hairline)
    vec4 pig = texture(uMakeupColorTex, vUv);
    if (pig.a > 0.002) {
      vec3 multCol = col * pig.rgb;
      vec3 softCol = blendSoftLight(col, pig.rgb);
      vec3 tintCol = mix(softCol, multCol, 0.36);
      // Preserve natural lip creases & specular highlights so lipstick never looks painted-on
      float baseLum = getLuma(col);
      float specKeep = smoothstep(0.68, 0.94, baseLum);
      tintCol = mix(tintCol, col + (pig.rgb - 0.5) * 0.16, specKeep * 0.45);
      col = mix(col, clamp(tintCol, 0.0, 1.0), clamp(pig.a * 0.95, 0.0, 0.82) * protect);
    }

    // 2. Optical Light Layer (R=highlight/gloss/catchlight, G=eyeBright, B=sclera/teeth)
    vec3 opt = texture(uMakeupLightTex, vUv).rgb;

    // Eye Brightening (sparkle + crisp iris contrast)
    float eb = opt.g;
    if (uHasMasks > 0.5 && eb < 0.01 && uGlobalEyeBright > 0.005) {
      eb = texture(uMaskB, vUv).b * uGlobalEyeBright * 0.75;
    }
    if (eb > 0.003) {
      vec3 brightEye = clamp((col - 0.30) * 1.26 + 0.36, 0.0, 1.0);
      col = mix(col, brightEye, clamp(eb * 0.78, 0.0, 0.85) * protect);
    }

    // Sclera Red-Vein Removal & Teeth Whitening
    float tw = opt.b;
    if (uHasTeethMask > 0.5 && uGlobalTeeth > 0.005) {
      tw = max(tw, texture(uTeethMask, vUv).r * uGlobalTeeth * 0.9);
    }
    if (tw > 0.003) {
      float lum = getLuma(col);
      // Only whiten bright enamel / sclera tones (avoids whitening dark mouth cavity!)
      float toothGate = smoothstep(0.18, 0.42, lum);
      vec3 neutral = vec3(lum);
      vec3 whitened = mix(col, neutral, 0.62) + vec3(0.095, 0.100, 0.115) * (1.0 - lum);
      col = mix(col, clamp(whitened, 0.0, 1.0), clamp(tw * toothGate * 0.88, 0.0, 0.9) * protect);
    }

    // Facial Highlight + Glossy Lip Specular + Catchlights
    if (opt.r > 0.003) {
      vec3 screenLift = 1.0 - (1.0 - col) * (1.0 - vec3(0.96, 0.95, 0.93) * opt.r * 0.72);
      // Extra crisp pinpoint glint for strong catchlights
      vec3 glint = col + vec3(1.0, 0.99, 0.97) * smoothstep(0.45, 0.95, opt.r) * 0.55;
      vec3 combined = max(screenLift, glint);
      col = mix(col, clamp(combined, 0.0, 1.0), clamp(opt.r, 0.0, 1.0) * protect);
    }
  } else if (uHasTeethMask > 0.5 && uGlobalTeeth > 0.005) {
    float tw = texture(uTeethMask, vUv).r * uGlobalTeeth * 0.9;
    float lum = getLuma(col);
    float toothGate = smoothstep(0.18, 0.42, lum);
    vec3 whitened = mix(col, vec3(lum), 0.6) + vec3(0.09, 0.095, 0.11) * (1.0 - lum);
    col = mix(col, clamp(whitened, 0.0, 1.0), clamp(tw * toothGate * 0.85, 0.0, 0.9) * protect);
  }

  // 3. Hair Gloss & Smoothness (silky highlight sheen on hair mask)
  if (uHairGloss > 0.005 && uHasMasks > 0.5) {
    float hairM = texture(uMaskA, vUv).a * protect;
    if (hairM > 0.01) {
      float lum = getLuma(col);
      // Silky ribbon specular highlight in mid-to-upper hair luminance + deeper rich roots
      float sheen = smoothstep(0.16, 0.52, lum) * (1.0 - smoothstep(0.68, 0.96, lum));
      vec3 glossy = col * (0.94 + 0.14 * smoothstep(0.12, 0.45, lum)) + vec3(0.13, 0.125, 0.12) * sheen;
      col = mix(col, clamp(glossy, 0.0, 1.0), uHairGloss * hairM * 0.85);
    }
  }

  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// ----------------------------------------------------------------------------
// PASS 3A: Static Un-distorted Background Plate + Golden-Angle Bokeh Blur
// ----------------------------------------------------------------------------
export const PASS3_BG_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uPass2Tex;     // unit 0
uniform sampler2D uCleanBgPlate; // unit 1
uniform sampler2D uBgImageTex;   // unit 2
uniform sampler2D uMaskA;        // unit 3 (person mask for bleed-free fallback bokeh)

uniform int uBgMode;          // 0=original, 1=solid, 2=preset/custom image
uniform vec3 uSolidColor;     // 0..1 RGB
uniform float uHasCleanBg;    // 0 or 1
uniform float uHasBgImage;    // 0 or 1
uniform float uHasPersonMask; // 0 or 1
uniform float uCanvasAspect;  // canvasW / canvasH
uniform float uBgAspect;      // bgW / bgH
uniform vec2 uTexelSize;
uniform float uBokehBlur;     // 0..1
uniform int uBokehStyle;      // 0=circle, 1=soft

vec2 coverUv(vec2 uv, float dstAspect, float srcAspect) {
  if (srcAspect <= 0.001 || dstAspect <= 0.001) return uv;
  vec2 res = uv - 0.5;
  if (dstAspect > srcAspect) {
    res.y *= srcAspect / dstAspect;
  } else {
    res.x *= dstAspect / srcAspect;
  }
  return clamp(res + 0.5, 0.001, 0.999);
}

vec3 sampleRawBg(vec2 uv) {
  if (uBgMode == 1) {
    // Studio solid backdrop with subtle natural center light falloff (skip vignette on pure white)
    float isNearWhite = step(0.94, min(uSolidColor.r, min(uSolidColor.g, uSolidColor.b)));
    float d = length((uv - vec2(0.5, 0.42)) * vec2(1.0, 1.15));
    float studioGrad = mix(1.07 - 0.16 * smoothstep(0.0, 0.95, d), 1.0, isNearWhite);
    return clamp(uSolidColor * studioGrad, 0.0, 1.0);
  }
  if (uBgMode == 2 && uHasBgImage > 0.5) {
    return texture(uBgImageTex, coverUv(uv, uCanvasAspect, uBgAspect)).rgb;
  }
  if (uHasCleanBg > 0.5) {
    vec2 cUv = clamp(uv, 0.001, 0.999);
    vec3 cleanBg = texture(uCleanBgPlate, cUv).rgb;
    if (uBokehBlur < 0.005 && uHasPersonMask > 0.5) {
      // Anti-distortion body liquify on original background:
      // Keep 100% razor-sharp untouched original photography everywhere outside the person footprint,
      // and ONLY reveal LaMa cleanBgPlate inside the original person silhouette where slimming opens gaps!
      vec3 origBg = texture(uPass2Tex, cUv).rgb;
      float origPerson = texture(uMaskA, cUv).r;
      return mix(origBg, cleanBg, smoothstep(0.01, 0.14, origPerson));
    }
    return cleanBg;
  }
  return texture(uPass2Tex, clamp(uv, 0.001, 0.999)).rgb;
}

void main() {
  if (uBokehBlur < 0.005 || uBgMode == 1) {
    fragColor = vec4(sampleRawBg(vUv), 1.0);
    return;
  }

  // 28-tap Golden-Angle Spiral Disk Bokeh Blur
  const int TAPS = 28;
  const float GOLDEN_ANGLE = 2.39996323;
  float maxRadiusPx = uBokehBlur * 26.0;
  vec3 acc = vec3(0.0);
  float wSum = 0.0;
  bool avoidFgBleed = (uBgMode == 0 && uHasCleanBg < 0.5 && uHasPersonMask > 0.5);

  for (int i = 0; i < TAPS; i++) {
    float fi = float(i);
    float rNorm = sqrt((fi + 0.5) / float(TAPS));
    float theta = fi * GOLDEN_ANGLE;
    vec2 offset = vec2(cos(theta), sin(theta)) * rNorm * maxRadiusPx * uTexelSize;
    vec2 sampleUv = clamp(vUv + offset, 0.001, 0.999);
    vec3 s = sampleRawBg(sampleUv);

    float w = 1.0;
    if (uBokehStyle == 0) {
      // Circle lens bokeh: emphasize crisp bright bokeh highlights
      float lum = dot(s, vec3(0.2126, 0.7152, 0.0722));
      w = 1.0 + 1.9 * smoothstep(0.66, 0.98, lum);
    } else {
      // Soft Gaussian bokeh
      w = exp(-rNorm * rNorm * 2.4);
    }

    if (avoidFgBleed) {
      float pMask = texture(uMaskA, sampleUv).r;
      w *= max(0.04, 1.0 - pMask * 0.96);
    }

    acc += s * w;
    wSum += w;
  }

  fragColor = vec4(clamp(acc / max(wSum, 1e-4), 0.0, 1.0), 1.0);
}
`;

// ----------------------------------------------------------------------------
// PASS 3B: Liquify Mesh + Foreground Composite (Anti-Distortion BG Protection)
// ----------------------------------------------------------------------------
export const PASS3_FG_LIQUIFY_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
in vec2 vScreenUv;
out vec4 fragColor;

uniform sampler2D uPass2Tex;           // unit 0
uniform sampler2D uMaskA;              // unit 1 (R = person alpha matte)
uniform sampler2D uDecontaminatedFg;   // unit 2 (optional matting decontaminated FG)
uniform sampler2D uStaticBgTex;        // unit 3 (static fboBg for ambient light matching)

uniform float uCompositeFgOnly; // 0 = opaque full-frame mesh, 1 = alpha-matted foreground only
uniform float uHasPersonMask;
uniform float uHasDecontamFg;
uniform float uEdgeFeather;     // 0..1
uniform float uDecontaminate;   // 0..1
uniform float uBgColorMatch;    // 0..1
uniform vec2 uTexelSize;

void main() {
  vec3 fg = texture(uPass2Tex, vUv).rgb;

  if (uCompositeFgOnly < 0.5) {
    fragColor = vec4(fg, 1.0);
    return;
  }

  // Compute alpha matte at liquified rest UV (person matte warps WITH the person!)
  // Preserve portrait matting's continuous hair-strand alpha directly — NEVER hard-threshold fine hair!
  float alpha = 1.0;
  if (uHasPersonMask > 0.5) {
    float rawA = texture(uMaskA, vUv).r;
    if (uEdgeFeather > 0.04) {
      float r = uEdgeFeather * 2.2;
      vec2 d = uTexelSize * r;
      float avgA = (
        rawA * 4.0 +
        texture(uMaskA, vUv + vec2(d.x, 0.0)).r +
        texture(uMaskA, vUv - vec2(d.x, 0.0)).r +
        texture(uMaskA, vUv + vec2(0.0, d.y)).r +
        texture(uMaskA, vUv - vec2(0.0, d.y)).r
      ) / 8.0;
      alpha = mix(rawA, avgA, uEdgeFeather * 0.55);
    } else {
      alpha = rawA;
    }
  } else {
    // Graceful fallback before AI person mask finishes loading:
    // Estimate backdrop color from upper corners and compute soft subject distance
    vec3 cTL = texture(uPass2Tex, vec2(0.04, 0.04)).rgb;
    vec3 cTR = texture(uPass2Tex, vec2(0.96, 0.04)).rgb;
    vec3 bgEst = mix(cTL, cTR, vUv.x);
    float colDist = length(fg - bgEst);
    float centerBias = 1.0 - smoothstep(0.22, 0.62, length((vUv - vec2(0.5, 0.56)) * vec2(1.25, 0.9)));
    alpha = clamp(smoothstep(0.06, 0.22, colDist) * 0.85 + centerBias * 0.55, 0.0, 1.0);
    alpha = smoothstep(0.25, 0.75, alpha);
  }

  // Edge decontamination (suppress background color spill along hair/shoulder edges)
  float edgeBand = 4.0 * alpha * (1.0 - alpha);
  if (uDecontaminate > 0.005 && edgeBand > 0.02) {
    if (uHasDecontamFg > 0.5) {
      vec3 cleanFg = texture(uDecontaminatedFg, vUv).rgb;
      fg = mix(fg, cleanFg, uDecontaminate * edgeBand * 0.9);
    } else {
      // Sample slightly inward toward higher alpha to replace edge color spill
      vec2 grad = vec2(
        texture(uMaskA, vUv + vec2(uTexelSize.x * 2.0, 0.0)).r - texture(uMaskA, vUv - vec2(uTexelSize.x * 2.0, 0.0)).r,
        texture(uMaskA, vUv + vec2(0.0, uTexelSize.y * 2.0)).r - texture(uMaskA, vUv - vec2(0.0, uTexelSize.y * 2.0)).r
      );
      float gLen = length(grad);
      if (gLen > 0.01) {
        vec2 inward = (grad / gLen) * uTexelSize * 4.0;
        vec3 innerCol = texture(uPass2Tex, clamp(vUv + inward, 0.001, 0.999)).rgb;
        fg = mix(fg, innerCol, uDecontaminate * edgeBand * 0.55);
      }
    }
  }

  // Ambient lighting & rim light-wrap harmonization with replacement background
  if (uBgColorMatch > 0.005) {
    vec3 bgLocal = texture(uStaticBgTex, clamp(vScreenUv, 0.001, 0.999)).rgb;
    vec3 bgAmb = (
      bgLocal +
      texture(uStaticBgTex, vec2(0.2, 0.25)).rgb +
      texture(uStaticBgTex, vec2(0.8, 0.25)).rgb +
      texture(uStaticBgTex, vec2(0.5, 0.75)).rgb
    ) * 0.25;
    // Soft ambient tint match + gentle edge light-wrap
    float fgLum = dot(fg, vec3(0.2126, 0.7152, 0.0722));
    float bgLum = max(dot(bgAmb, vec3(0.2126, 0.7152, 0.0722)), 0.05);
    vec3 tintMatched = fg * mix(vec3(1.0), clamp(bgAmb / bgLum, 0.75, 1.3), 0.35);
    fg = mix(fg, tintMatched, uBgColorMatch * 0.55);
    // Subtle rim light wrap along silhouette
    fg = mix(fg, clamp(fg + bgLocal * 0.22 * (1.0 - fgLum * 0.5), 0.0, 1.0), edgeBand * uBgColorMatch * 0.45);
  }

  fragColor = vec4(clamp(fg, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
}
`;

// ----------------------------------------------------------------------------
// PASS 4: Relight + Full 16-bit Color Grading + Curves + 8-HSL + 3-Wheel +
//         Dual 3D LUT (Style + AI ColorMatch w/ Skin Protect) + 8 Local Masks
// ----------------------------------------------------------------------------
export const PASS4_COLOR_FRAG = `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uInputTex;      // unit 0: Pass 3 output
uniform sampler2D uCurveTex;      // unit 1: 256x1 RGBA (R, G, B, MasterRGB)
uniform sampler2D uStyleLutTex;   // unit 2: 1089x33 Style 3D LUT
uniform sampler2D uMatchLutTex;   // unit 3: 1089x33 AI ColorMatch 3D LUT
uniform sampler2D uMaskA;         // unit 4: person, faceSkin, skin, hair
uniform sampler2D uMaskB;         // unit 5: clothes, background, eyes, lips
uniform sampler2D uBrushMasksTex; // unit 6: packed brush local masks (R,G,B,A)
uniform sampler2D uWarpMaskUvTex; // unit 7: optional PASS3 inverse warp flow (128/255 == 0.0)

uniform vec2 uTexelSize;
uniform float uHasMasks;
uniform float uHasWarpMaskUv;
uniform float uWarpMaskMaxShift;

// AI 2.5D Studio Relight
uniform vec3 uRelight; // x=intensity (0..1), y=angleRad, z=warmth (-1..1)

// Basic Tone & WB
uniform vec4 uToneA; // temp (-1..1), tint (-1..1), exposure (-3..3), brightness (-1..1)
uniform vec4 uToneB; // contrast (-1..1), highlights (-1..1), shadows (-1..1), whites (-1..1)
uniform vec4 uToneC; // blacks (-1..1), clarity (-1..1), dehaze (-1..1), vibrance (-1..1)
uniform vec2 uToneD; // saturation (-1..1), bw (0 or 1)

// Tone curve active flag
uniform float uHasCurve;

// 8-color HSL: red, orange, yellow, green, aqua, blue, purple, magenta
uniform float uHasHsl;
uniform vec3 uHsl[8]; // (h, s, l) normalized -1..1

// 3-Wheel Color Grading
uniform float uHasColorGrading;
uniform vec3 uCgShadows;    // hueDeg (0..360), sat (0..1), lum (-1..1)
uniform vec3 uCgMidtones;
uniform vec3 uCgHighlights;
uniform float uCgBalance;   // -1..1

// Dual 3D LUTs
uniform float uHasStyleLut;
uniform float uStyleLutIntensity; // 0..1
uniform float uStyleLutDual;      // 0 = 1089x33 single LUT, 1 = 1089x66 FG/BG dual LUT
uniform float uHasMatchLut;
uniform float uMatchLutIntensity; // 0..2
uniform float uMatchSkinProtect;  // 0..1

// Up to 8 Local Masks
uniform int uNumLocalMasks;
// type: 0=person,1=skin,2=hair,3=clothes,4=bg,5=eyes,6=lips,7=linear,8=radial,9=brush
uniform int uLocalType[8];
uniform vec4 uLocalParams[8]; // inverted (0/1), feather (0..1), opacity (0..1), brushCh (0..3)
uniform vec4 uLocalGeomA[8];  // x1/cx, y1/cy, x2/rx, y2/ry
uniform vec4 uLocalGeomB[8];  // rotRad, 0, 0, 0
uniform vec4 uLocalAdjA[8];   // exposure (-3..3), temp (-1..1), tint (-1..1), contrast (-1..1)
uniform vec4 uLocalAdjB[8];   // saturation (-1..1), clarity (-1..1), highlights (-1..1), shadows (-1..1)

// Optional mask overlay preview
uniform int uOverlayMode;      // 0=off, 1=localMaskIndex, 2=person, 3=skin
uniform int uOverlayMaskIndex; // index in uLocal* when uOverlayMode == 1

float getLuma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float detectSkinFallback(vec3 rgb) {
  float y  =  0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b;
  float cb = -0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b + 0.5;
  float cr =  0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b + 0.5;
  float wY  = smoothstep(0.10, 0.24, y) * (1.0 - smoothstep(0.92, 0.99, y));
  float wCb = smoothstep(0.28, 0.35, cb) * (1.0 - smoothstep(0.50, 0.56, cb));
  float wCr = smoothstep(0.50, 0.54, cr) * (1.0 - smoothstep(0.69, 0.75, cr));
  return clamp(wY * wCb * wCr, 0.0, 1.0);
}

vec3 rgb2hsl(vec3 c) {
  float maxC = max(c.r, max(c.g, c.b));
  float minC = min(c.r, min(c.g, c.b));
  float d = maxC - minC;
  float l = 0.5 * (maxC + minC);
  float s = 0.0;
  float h = 0.0;
  if (d > 1e-5) {
    s = l > 0.5 ? d / max(2.0 - maxC - minC, 1e-5) : d / max(maxC + minC, 1e-5);
    if (maxC == c.r) {
      h = (c.g - c.b) / d + (c.g < c.b ? 6.0 : 0.0);
    } else if (maxC == c.g) {
      h = (c.b - c.r) / d + 2.0;
    } else {
      h = (c.r - c.g) / d + 4.0;
    }
    h *= 60.0;
  }
  return vec3(h, s, l);
}

float hue2rgb(float p, float q, float t) {
  if (t < 0.0) t += 1.0;
  if (t > 1.0) t -= 1.0;
  if (t < 1.0 / 6.0) return p + (q - p) * 6.0 * t;
  if (t < 0.5) return q;
  if (t < 2.0 / 3.0) return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
  return p;
}

vec3 hsl2rgb(vec3 hsl) {
  float h = mod(hsl.x, 360.0) / 360.0;
  float s = clamp(hsl.y, 0.0, 1.0);
  float l = clamp(hsl.z, 0.0, 1.0);
  if (s < 1e-5) return vec3(l);
  float q = l < 0.5 ? l * (1.0 + s) : l + s - l * s;
  float p = 2.0 * l - q;
  return vec3(
    hue2rgb(p, q, h + 1.0 / 3.0),
    hue2rgb(p, q, h),
    hue2rgb(p, q, h - 1.0 / 3.0)
  );
}

// Smooth raised-cosine angular weight centered at centerDeg with half-width halfWidthDeg
float hueBandWeight(float hDeg, float centerDeg, float halfWidthDeg) {
  float diff = abs(mod(hDeg - centerDeg + 540.0, 360.0) - 180.0);
  float t = clamp(diff / halfWidthDeg, 0.0, 1.0);
  return 0.5 * (1.0 + cos(t * 3.14159265));
}

// Exact 33x33x33 3D LUT trilinear sampling on unified 1089x33 (or 1089x66 dual FG/BG) strip
vec3 sampleLut3DBand(sampler2D lutTex, vec3 rgb, float rowOffset, float totalRows) {
  vec3 c = clamp(rgb, 0.0, 1.0);
  const float SIZE = 33.0;
  const float MAX_IDX = 32.0;
  float bVal = c.b * MAX_IDX;
  float b0 = floor(bVal);
  float b1 = min(b0 + 1.0, MAX_IDX);
  float bf = bVal - b0;

  float rCoord = c.r * MAX_IDX;
  float u0 = (b0 * SIZE + rCoord + 0.5) / (SIZE * SIZE);
  float u1 = (b1 * SIZE + rCoord + 0.5) / (SIZE * SIZE);
  float v  = (rowOffset + c.g * MAX_IDX + 0.5) / totalRows;

  vec3 col0 = texture(lutTex, vec2(u0, v)).rgb;
  vec3 col1 = texture(lutTex, vec2(u1, v)).rgb;
  return mix(col0, col1, bf);
}

vec3 sampleLut3D(sampler2D lutTex, vec3 rgb) {
  return sampleLut3DBand(lutTex, rgb, 0.0, 33.0);
}

vec3 hueSatToTint(float hueDeg, float sat) {
  vec3 pure = hsl2rgb(vec3(hueDeg, 1.0, 0.5));
  return (pure - 0.5) * sat;
}

vec3 applyWhiteBalance(vec3 col, float temp, float tint) {
  if (abs(temp) < 1e-4 && abs(tint) < 1e-4) return col;
  vec3 wb = vec3(
    1.0 + temp * 0.24 + tint * 0.07,
    1.0 + temp * 0.02 - tint * 0.16,
    1.0 - temp * 0.26 + tint * 0.09
  );
  float lumaBefore = getLuma(col);
  vec3 shifted = max(col * wb, vec3(0.0));
  float lumaAfter = max(getLuma(shifted), 0.005);
  float lumaRatio = clamp(lumaBefore / lumaAfter, 0.5, 2.0);
  // Preserve ~65% of original luminance so WB shifts color cleanly without erratic exposure jumps or black-floor noise amplification
  return clamp(shifted * mix(1.0, lumaRatio, 0.65), 0.0, 1.0);
}

float evalLocalMask(int idx, vec2 uv, vec4 maskA, vec4 maskB, float skinFb) {
  int mType = uLocalType[idx];
  vec4 params = uLocalParams[idx];
  float inverted = params.x;
  float feather = params.y;
  float opacity = params.z;
  int brushCh = int(params.w + 0.5);

  float m = 0.0;
  if (mType == 0) {
    m = uHasMasks > 0.5 ? maskA.r : 1.0;
  } else if (mType == 1) {
    m = uHasMasks > 0.5 ? max(maskA.g, maskA.b) : skinFb;
  } else if (mType == 2) {
    m = maskA.a;
  } else if (mType == 3) {
    m = maskB.r;
  } else if (mType == 4) {
    m = uHasMasks > 0.5 ? max(maskB.g, 1.0 - maskA.r) : 0.0;
  } else if (mType == 5) {
    m = maskB.b;
  } else if (mType == 6) {
    m = maskB.a;
  } else if (mType == 7) {
    // Linear gradient from (x1, y1) -> (x2, y2)
    vec4 g = uLocalGeomA[idx];
    vec2 p1 = g.xy;
    vec2 p2 = g.zw;
    vec2 dir = p2 - p1;
    float len2 = max(dot(dir, dir), 1e-4);
    float proj = dot(uv - p1, dir) / len2;
    float halfF = max(0.02, feather * 0.65);
    m = 1.0 - smoothstep(0.5 - halfF, 0.5 + halfF, proj);
  } else if (mType == 8) {
    // Radial ellipse centered at (cx, cy) with radii (rx, ry) and rotation
    vec4 g = uLocalGeomA[idx];
    float rot = uLocalGeomB[idx].x;
    vec2 d = uv - g.xy;
    float c = cos(-rot);
    float s = sin(-rot);
    vec2 rd = vec2(d.x * c - d.y * s, d.x * s + d.y * c);
    float dist = length(rd / max(g.zw, vec2(0.01)));
    float inner = max(0.0, 1.0 - max(0.05, feather));
    m = 1.0 - smoothstep(inner, 1.0 + feather * 0.25, dist);
  } else if (mType == 9) {
    vec4 bm = texture(uBrushMasksTex, uv);
    if (brushCh == 0) m = bm.r;
    else if (brushCh == 1) m = bm.g;
    else if (brushCh == 2) m = bm.b;
    else m = bm.a;
  }

  // Soft feather shaping for semantic masks
  if (mType <= 6 && feather > 0.02) {
    float band = mix(0.02, 0.35, feather);
    m = smoothstep(0.5 - band, 0.5 + band, m);
  }

  if (inverted > 0.5) {
    m = 1.0 - m;
  }
  return clamp(m * opacity, 0.0, 1.0);
}

void main() {
  vec3 col = texture(uInputTex, vUv).rgb;
  vec2 maskUv = vUv;
  if (uHasWarpMaskUv > 0.5) {
    vec2 wDelta = (texture(uWarpMaskUvTex, vUv).rg - (128.0 / 255.0)) * (255.0 / 127.0) * uWarpMaskMaxShift;
    maskUv = clamp(vUv + wDelta, 0.0, 1.0);
  }
  vec4 maskA = uHasMasks > 0.5 ? texture(uMaskA, maskUv) : vec4(0.0);
  vec4 maskB = uHasMasks > 0.5 ? texture(uMaskB, maskUv) : vec4(0.0);
  float skinFb = detectSkinFallback(col);

  // ------------------------------------------------------------------
  // 1. AI 2.5D Studio Relight (directional softbox shading)
  // ------------------------------------------------------------------
  if (uRelight.x > 0.005) {
    float intensity = uRelight.x;
    vec2 lightDir = vec2(cos(uRelight.y), sin(uRelight.y));
    float warmth = uRelight.z;
    // Directional studio softbox falloff across frame + 2.5D luminance gradient wrap
    float proj = dot(vUv - vec2(0.5, 0.45), lightDir);
    float softbox = smoothstep(-0.65, 0.75, proj);
    // Estimate local 2.5D relief normal from neighboring luminance
    float lR = getLuma(texture(uInputTex, vUv + vec2(uTexelSize.x * 3.0, 0.0)).rgb);
    float lL = getLuma(texture(uInputTex, vUv - vec2(uTexelSize.x * 3.0, 0.0)).rgb);
    float lD = getLuma(texture(uInputTex, vUv + vec2(0.0, uTexelSize.y * 3.0)).rgb);
    float lU = getLuma(texture(uInputTex, vUv - vec2(0.0, uTexelSize.y * 3.0)).rgb);
    vec2 grad = vec2(lL - lR, lU - lD);
    float relief = clamp(dot(grad, lightDir) * 3.2, -0.35, 0.55);

    float subjectW = uHasMasks > 0.5 ? mix(0.45, 1.0, maskA.r) : 1.0;
    vec3 lightTint = vec3(
      1.0 + max(warmth, 0.0) * 0.24 - max(-warmth, 0.0) * 0.14,
      1.0 + warmth * 0.04,
      1.0 - max(warmth, 0.0) * 0.22 + max(-warmth, 0.0) * 0.24
    );
    float gain = 1.0 + (softbox * 0.42 + relief * 0.25 - 0.08) * intensity * subjectW;
    vec3 lit = col * mix(vec3(1.0), lightTint * gain, intensity * 0.85);
    col = clamp(lit, 0.0, 1.0);
  }

  // ------------------------------------------------------------------
  // 2. White Balance (Temp & Tint)
  // ------------------------------------------------------------------
  col = applyWhiteBalance(col, uToneA.x, uToneA.y);

  // ------------------------------------------------------------------
  // 3. Basic Tone (Exposure, Brightness, Contrast, Highlights, Shadows, Whites, Blacks)
  // ------------------------------------------------------------------
  float exposure   = uToneA.z;
  float brightness = uToneA.w;
  float contrast   = uToneB.x;
  float highlights = uToneB.y;
  float shadows    = uToneB.z;
  float whites     = uToneB.w;
  float blacks     = uToneC.x;
  float clarity    = uToneC.y;
  float dehaze     = uToneC.z;
  float vibrance   = uToneC.w;
  float saturation = uToneD.x;
  float bwMode     = uToneD.y;

  // Exposure in linear-aware space (retain HDR headroom > 1.0 so Highlights can recover
  // bright cheeks, white clothing, and backlit sky instead of flattening hard-clipped white!)
  bool hasHdrHeadroom = false;
  if (abs(exposure) > 1e-4) {
    vec3 lin = pow(max(col, vec3(0.0)), vec3(2.2));
    lin *= pow(2.0, exposure);
    col = pow(max(lin, vec3(0.0)), vec3(1.0 / 2.2));
    hasHdrHeadroom = exposure > 1e-4;
  }

  // Ceivi Studio Brightness (midtone-centered lift without crushing shadows or clipping HDR headroom)
  if (abs(brightness) > 1e-4) {
    float gammaExp = pow(2.0, -brightness * 0.65);
    col = pow(max(col, vec3(0.0)), vec3(gammaExp));
    if (!hasHdrHeadroom) {
      col = min(col, vec3(1.0));
    }
  }

  // Highlights & Shadows (operates directly on unclipped HDR headroom from Exposure)
  if (abs(highlights) > 1e-4 || abs(shadows) > 1e-4) {
    float lum = getLuma(col);
    float hiW = smoothstep(0.42, 0.96, min(lum, 1.0));
    if (highlights < 0.0) {
      // Keep full recovery for HDR excess (>1.0), while gently protecting pure SDR white point
      // so white clothing & sky bokeh never turn muddy gray when pulling highlights down.
      float specPreserve = 1.0 - 0.35 * smoothstep(0.92, 1.0, lum) * (1.0 - smoothstep(1.0, 1.18, lum));
      hiW *= specPreserve;
    }
    float shW = 1.0 - smoothstep(0.04, 0.56, lum);
    float delta = highlights * hiW * 0.34 + shadows * shW * 0.38;
    // Scale proportionally in midtones/highlights to preserve chroma, but bound the ratio and
    // fade to additive lift near black so JPEG compression noise in deep shadows never explodes.
    float maxLum = hasHdrHeadroom ? max(1.0, lum) : 1.0;
    float targetLum = clamp(lum + delta, 0.0, maxLum);
    float safeRatio = clamp(targetLum / max(lum, 0.025), 0.0, 2.5);
    float propW = smoothstep(0.015, 0.14, lum) * 0.65;
    col = max(mix(col + vec3(delta), col * safeRatio, propW), vec3(0.0));
    if (!hasHdrHeadroom) {
      col = min(col, vec3(1.0));
    }
  }

  // Chroma-preserving C1-smooth filmic highlight shoulder for residual HDR headroom > 0.84:
  // midtones/shadows (<= 0.84) stay bit-exact, while bright skin/whites roll smoothly into [0.84, 1.0)
  // without harsh RGB channel clipping or hue twist.
  if (hasHdrHeadroom) {
    const float KNEE = 0.84;
    const float HEADROOM = 1.0 - KNEE;
    float maxC = max(col.r, max(col.g, col.b));
    if (maxC > KNEE) {
      float t = min((maxC - KNEE) / HEADROOM, 12.0);
      float e = exp(-2.0 * t);
      float th = (1.0 - e) / (1.0 + e); // overflow-free exact tanh(t)
      float compressed = KNEE + HEADROOM * th;
      col *= compressed / max(maxC, 1e-5);
    }
    col = clamp(col, 0.0, 1.0);
  }

  // Whites & Blacks
  if (abs(whites) > 1e-4 || abs(blacks) > 1e-4) {
    float bp = -blacks * 0.14;
    float wp = 1.0 - whites * 0.18;
    col = clamp((col - bp) / max(wp - bp, 0.15), 0.0, 1.0);
  }

  // Contrast (smooth S-curve around 0.5)
  if (abs(contrast) > 1e-4) {
    float cFactor = 1.0 + contrast * 0.72;
    vec3 linC = (col - 0.5) * cFactor + 0.5;
    // Soft S-curve blend for photographic contrast
    vec3 sCurve = col * col * (3.0 - 2.0 * col);
    col = clamp(mix(linC, mix(col, sCurve, contrast * 0.75), 0.35), 0.0, 1.0);
  }

  // Dehaze (atmospheric contrast + dark-channel recovery + gentle chroma)
  if (abs(dehaze) > 1e-4) {
    if (dehaze > 0.0) {
      float lift = dehaze * 0.12;
      col = clamp((col - lift) / (1.0 - lift * 0.85), 0.0, 1.0);
      float lum = getLuma(col);
      col = clamp(mix(vec3(lum), col, 1.0 + dehaze * 0.25), 0.0, 1.0);
    } else {
      // Negative dehaze: dreamy atmospheric mist
      float mist = -dehaze * 0.28;
      col = mix(col, vec3(0.82, 0.84, 0.88), mist * (1.0 - getLuma(col) * 0.35));
    }
  }

  // Clarity (local midtone micro-contrast)
  if (abs(clarity) > 1e-4) {
    vec2 d = uTexelSize * 4.5;
    vec3 blur = (
      texture(uInputTex, vUv + vec2( d.x,  0.0)).rgb +
      texture(uInputTex, vUv + vec2(-d.x,  0.0)).rgb +
      texture(uInputTex, vUv + vec2( 0.0,  d.y)).rgb +
      texture(uInputTex, vUv + vec2( 0.0, -d.y)).rgb +
      texture(uInputTex, vUv + vec2( d.x,  d.y)).rgb +
      texture(uInputTex, vUv + vec2(-d.x, -d.y)).rgb +
      texture(uInputTex, vUv + vec2( d.x, -d.y)).rgb +
      texture(uInputTex, vUv + vec2(-d.x,  d.y)).rgb
    ) * 0.125;
    float origL = getLuma(texture(uInputTex, vUv).rgb);
    float blurL = getLuma(blur);
    float midGate = 4.0 * origL * (1.0 - origL);
    col = clamp(col + (origL - blurL) * clarity * 1.15 * midGate, 0.0, 1.0);
  }

  // Vibrance (smart skin-protecting saturation) & Saturation
  if (abs(vibrance) > 1e-4) {
    float maxC = max(col.r, max(col.g, col.b));
    float minC = min(col.r, min(col.g, col.b));
    float curSat = maxC - minC;
    float skinAtten = 1.0 - skinFb * 0.45;
    float amt = vibrance * (1.0 - curSat) * skinAtten * 0.75;
    float lum = getLuma(col);
    col = clamp(mix(vec3(lum), col, 1.0 + amt), 0.0, 1.0);
  }
  if (abs(saturation) > 1e-4) {
    float lum = getLuma(col);
    col = clamp(mix(vec3(lum), col, 1.0 + saturation), 0.0, 1.0);
  }

  // ------------------------------------------------------------------
  // 4. 4-Channel Monotone Cubic Tone Curve (Master RGB -> R, G, B)
  // ------------------------------------------------------------------
  if (uHasCurve > 0.5) {
    col.r = texture(uCurveTex, vec2(clamp(col.r, 0.0, 1.0), 0.5)).a;
    col.g = texture(uCurveTex, vec2(clamp(col.g, 0.0, 1.0), 0.5)).a;
    col.b = texture(uCurveTex, vec2(clamp(col.b, 0.0, 1.0), 0.5)).a;

    col.r = texture(uCurveTex, vec2(clamp(col.r, 0.0, 1.0), 0.5)).r;
    col.g = texture(uCurveTex, vec2(clamp(col.g, 0.0, 1.0), 0.5)).g;
    col.b = texture(uCurveTex, vec2(clamp(col.b, 0.0, 1.0), 0.5)).b;
  }

  // ------------------------------------------------------------------
  // 5. 8-Color HSL + Photographic B&W Mode
  // ------------------------------------------------------------------
  if (uHasHsl > 0.5 || bwMode > 0.5) {
    vec3 hsl = rgb2hsl(col);
    float h = hsl.x;
    float s = hsl.y;
    float l = hsl.z;

    if (uHasHsl > 0.5 && s > 0.01) {
      float centers[8] = float[8](0.0, 30.0, 60.0, 120.0, 180.0, 225.0, 275.0, 320.0);
      float widths[8]  = float[8](32.0, 32.0, 42.0, 60.0, 52.0, 50.0, 48.0, 42.0);
      float dh = 0.0;
      float ds = 0.0;
      float dl = 0.0;
      for (int i = 0; i < 8; i++) {
        float w = hueBandWeight(h, centers[i], widths[i]);
        dh += w * uHsl[i].x;
        ds += w * uHsl[i].y;
        dl += w * uHsl[i].z;
      }
      // Hue shift up to +/- 32 deg, saturation multiplicative, luminance gated by chroma
      h = mod(h + dh * 32.0 + 360.0, 360.0);
      s = clamp(s * (1.0 + ds * 0.95) + ds * 0.06 * smoothstep(0.03, 0.2, s), 0.0, 1.0);
      float satGate = smoothstep(0.02, 0.28, hsl.y);
      l = clamp(l + dl * 0.30 * satGate * (1.0 - abs(l - 0.5)), 0.0, 1.0);
      col = hsl2rgb(vec3(h, s, l));
    }

    if (bwMode > 0.5) {
      float bwLum = dot(col, vec3(0.299, 0.587, 0.114));
      // Subtle classic silver-halide micro-contrast curve
      bwLum = clamp(mix(bwLum, bwLum * bwLum * (3.0 - 2.0 * bwLum), 0.12), 0.0, 1.0);
      col = vec3(bwLum);
    }
  }

  // ------------------------------------------------------------------
  // 6. 3-Wheel Color Grading (Shadows / Midtones / Highlights + Balance)
  // ------------------------------------------------------------------
  if (uHasColorGrading > 0.5) {
    float lum = getLuma(col);
    float pivot = clamp(0.5 + uCgBalance * 0.28, 0.15, 0.85);
    float shW = 1.0 - smoothstep(0.0, pivot, lum);
    float hiW = smoothstep(pivot, 1.0, lum);
    float midW = clamp(1.0 - shW - hiW, 0.0, 1.0);
    // Boost midtone overlap smoothly
    midW = max(midW, 4.0 * lum * (1.0 - lum) * 0.65);

    vec3 shTint  = hueSatToTint(uCgShadows.x, uCgShadows.y) * 0.42;
    vec3 midTint = hueSatToTint(uCgMidtones.x, uCgMidtones.y) * 0.38;
    vec3 hiTint  = hueSatToTint(uCgHighlights.x, uCgHighlights.y) * 0.42;

    col += shTint * shW + midTint * midW + hiTint * hiW;
    col += vec3(uCgShadows.z * shW + uCgMidtones.z * midW + uCgHighlights.z * hiW) * 0.22;
    col = clamp(col, 0.0, 1.0);
  }

  // ------------------------------------------------------------------
  // 7. Multi-Zone 3D LUT Sampling (1-Zone 1089x33, 2-Zone FG/BG 1089x66, 3-Zone Skin/Cloth/BG 1089x99)
  // ------------------------------------------------------------------
  if (uHasStyleLut > 0.5 && uStyleLutIntensity > 0.002) {
    vec3 lutCol;
    if (uStyleLutDual > 1.5) {
      vec3 skinLutCol  = sampleLut3DBand(uStyleLutTex, col, 0.0, 99.0);
      vec3 clothLutCol = sampleLut3DBand(uStyleLutTex, col, 33.0, 99.0);
      vec3 bgLutCol    = sampleLut3DBand(uStyleLutTex, col, 66.0, 99.0);
      if (uHasMasks > 0.5) {
        float personW = clamp(maskA.r, 0.0, 1.0);
        // Include eyes/lips with skin zone so facial features never show a seam against cloth LUT
        float rawSkin = clamp(max(max(maskA.g, maskA.b), max(maskB.b, maskB.a)), 0.0, 1.0);
        float wSkin   = rawSkin;
        float wCloth  = clamp(personW - rawSkin, 0.0, 1.0);
        float wBg     = clamp(1.0 - max(personW, rawSkin), 0.0, 1.0);
        float wSum    = max(wSkin + wCloth + wBg, 1e-4);
        lutCol = (skinLutCol * wSkin + clothLutCol * wCloth + bgLutCol * wBg) / wSum;
      } else {
        lutCol = mix(mix(bgLutCol, clothLutCol, 0.45), skinLutCol, skinFb);
      }
    } else if (uStyleLutDual > 0.5) {
      vec3 fgLutCol = sampleLut3DBand(uStyleLutTex, col, 0.0, 66.0);
      vec3 bgLutCol = sampleLut3DBand(uStyleLutTex, col, 33.0, 66.0);
      float personW = uHasMasks > 0.5 ? clamp(maskA.r, 0.0, 1.0) : 1.0;
      lutCol = mix(bgLutCol, fgLutCol, personW);
    } else {
      lutCol = sampleLut3D(uStyleLutTex, col);
    }
    col = mix(col, lutCol, clamp(uStyleLutIntensity, 0.0, 1.0));
  }

  if (uHasMatchLut > 0.5 && uMatchLutIntensity > 0.002) {
    vec3 matchCol = sampleLut3D(uMatchLutTex, col);
    float skinW = uHasMasks > 0.5 ? max(maskA.g, maskA.b * 0.85) : skinFb;
    float effIntensity = uMatchLutIntensity * (1.0 - uMatchSkinProtect * 0.78 * skinW);
    // Support 0..200% (0..2.0) with graceful clamping
    col = clamp(mix(col, matchCol, effIntensity), 0.0, 1.0);
  }

  // ------------------------------------------------------------------
  // 8. Local Semantic / Geometric / Brush Masks (up to 8 enabled)
  // ------------------------------------------------------------------
  float overlayHighlight = 0.0;
  for (int i = 0; i < 8; i++) {
    if (i >= uNumLocalMasks) break;
    float w = evalLocalMask(i, vUv, maskA, maskB, skinFb);
    if (uOverlayMode == 1 && i == uOverlayMaskIndex) {
      overlayHighlight = w;
    }
    if (w < 0.002) continue;

    vec4 adjA = uLocalAdjA[i]; // exposure, temp, tint, contrast
    vec4 adjB = uLocalAdjB[i]; // saturation, clarity, highlights, shadows

    vec3 localCol = col;
    if (abs(adjA.y) > 1e-4 || abs(adjA.z) > 1e-4) {
      localCol = applyWhiteBalance(localCol, adjA.y, adjA.z);
    }
    if (abs(adjA.x) > 1e-4) {
      localCol = clamp(localCol * pow(2.0, adjA.x * 0.75), 0.0, 1.0);
    }
    if (abs(adjB.z) > 1e-4 || abs(adjB.w) > 1e-4) {
      float lum = getLuma(localCol);
      float hiW = smoothstep(0.45, 0.95, lum);
      float shW = 1.0 - smoothstep(0.05, 0.55, lum);
      localCol = clamp(localCol + vec3(adjB.z * hiW * 0.30 + adjB.w * shW * 0.34), 0.0, 1.0);
    }
    if (abs(adjA.w) > 1e-4) {
      localCol = clamp((localCol - 0.5) * (1.0 + adjA.w * 0.65) + 0.5, 0.0, 1.0);
    }
    if (abs(adjB.x) > 1e-4) {
      float lum = getLuma(localCol);
      localCol = clamp(mix(vec3(lum), localCol, 1.0 + adjB.x), 0.0, 1.0);
    }
    if (abs(adjB.y) > 1e-4) {
      vec2 d = uTexelSize * 3.0;
      float cL = getLuma(localCol);
      float bL = 0.25 * (
        getLuma(texture(uInputTex, vUv + vec2(d.x, 0.0)).rgb) +
        getLuma(texture(uInputTex, vUv - vec2(d.x, 0.0)).rgb) +
        getLuma(texture(uInputTex, vUv + vec2(0.0, d.y)).rgb) +
        getLuma(texture(uInputTex, vUv - vec2(0.0, d.y)).rgb)
      );
      localCol = clamp(localCol + (cL - bL) * adjB.y * 0.9, 0.0, 1.0);
    }

    col = mix(col, localCol, w);
  }

  // Optional Red Mask Overlay Visualization (Ceivi Studio / Lightroom style)
  if (uOverlayMode == 2) {
    overlayHighlight = uHasMasks > 0.5 ? maskA.r : 0.0;
  } else if (uOverlayMode == 3) {
    overlayHighlight = uHasMasks > 0.5 ? max(maskA.g, maskA.b) : skinFb;
  }
  if (overlayHighlight > 0.01) {
    col = mix(col, vec3(1.0, 0.20, 0.28), overlayHighlight * 0.44);
  }

  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// ----------------------------------------------------------------------------
// PASS 5: Final Screen Output — Unsharp Mask + Geometry (Crop/Rot/Flip/Dist) +
//         Post-Crop Vignette + Photographic Film Grain
// ----------------------------------------------------------------------------
export const PASS5_OUTPUT_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uInputTex; // unit 0: Pass 4 output
uniform vec2 uTexelSize;     // 1.0 / sourceTexSize
uniform float uSrcAspect;    // sourceW / sourceH
uniform float uOutAspect;    // outputW / outputH

// Geometry
uniform vec4 uCropRect;      // x, y, w, h in [0..1]
uniform float uRotationRad;  // radians
uniform vec2 uFlip;          // x=flipH (0/1), y=flipV (0/1) in display frame
uniform int uQuarterTurns;   // clockwise 90° turns (0..3)
uniform float uDistortion;   // -1..1 lens barrel/pincushion
uniform vec4 uTileRect;      // sub-tile in output [0..1] (0,0,1,1 for full frame)
uniform vec2 uTilePixelOffset; // bottom-left pixel offset for seamless grain across tiles

// Finishing Effects
uniform float uSharpen;       // 0..1
uniform float uSharpenRadius; // resolution-scaled unsharp radius (>= 1.0)
uniform float uGrain;         // 0..1
uniform float uVignette;      // -1..1

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

vec2 orientToSource(vec2 o) {
  if (uQuarterTurns == 1) return vec2(o.y, 1.0 - o.x);
  if (uQuarterTurns == 2) return vec2(1.0 - o.x, 1.0 - o.y);
  if (uQuarterTurns == 3) return vec2(1.0 - o.y, o.x);
  return o;
}

// Geometry chain (mirrored 1:1 by frontend/src/lib/geometry.ts — keep in sync!):
// output uv -> crop rect (display frame) -> straighten around crop center (aspect-correct)
// -> lens distortion -> flip (display frame) -> quarter turns -> source uv.
vec2 transformGeometryUv(vec2 outUv) {
  // 1. Map output [0..1] into crop rectangle of the display frame
  vec2 o = uCropRect.xy + outUv * uCropRect.zw;

  // 2. Straighten rotation around crop center (aspect-correct in display frame)
  vec2 center = uCropRect.xy + uCropRect.zw * 0.5;
  if (abs(uRotationRad) > 1e-4) {
    vec2 d = o - center;
    d.x *= uSrcAspect;
    float c = cos(-uRotationRad);
    float s = sin(-uRotationRad);
    vec2 r = vec2(d.x * c - d.y * s, d.x * s + d.y * c);
    r.x /= max(uSrcAspect, 1e-4);
    o = center + r;
  }

  // 3. Radial lens distortion correction (-1 barrel .. +1 pincushion)
  if (abs(uDistortion) > 1e-3) {
    vec2 p = o - vec2(0.5);
    p.x *= uSrcAspect;
    float r2 = dot(p, p);
    float k = uDistortion * 0.38;
    float scale = k < 0.0 ? (1.0 + k * 0.45) : 1.0;
    vec2 dp = p * (1.0 + k * r2) * scale;
    dp.x /= max(uSrcAspect, 1e-4);
    o = dp + vec2(0.5);
  }

  // 4. Flip inside the display frame, then undo quarter turns into source space
  if (uFlip.x > 0.5) o.x = 1.0 - o.x;
  if (uFlip.y > 0.5) o.y = 1.0 - o.y;
  return orientToSource(o);
}

void main() {
  vec4 tile = (uTileRect.z > 0.0 && uTileRect.w > 0.0) ? uTileRect : vec4(0.0, 0.0, 1.0, 1.0);
  vec2 fullUv = tile.xy + vUv * tile.zw;
  vec2 srcUv = transformGeometryUv(fullUv);

  // Clean darkroom matte outside rotated/distorted frame
  if (srcUv.x < 0.0 || srcUv.x > 1.0 || srcUv.y < 0.0 || srcUv.y > 1.0) {
    fragColor = vec4(0.055, 0.059, 0.071, 1.0); // #0E0F12 app background
    return;
  }

  vec3 col = texture(uInputTex, srcUv).rgb;

  // 1. Resolution-Aware Unsharp Mask Sharpening
  if (uSharpen > 0.005) {
    vec2 d = uTexelSize * (1.15 * max(uSharpenRadius, 1.0));
    vec3 blur = (
      texture(uInputTex, srcUv + vec2( d.x,  0.0)).rgb +
      texture(uInputTex, srcUv + vec2(-d.x,  0.0)).rgb +
      texture(uInputTex, srcUv + vec2( 0.0,  d.y)).rgb +
      texture(uInputTex, srcUv + vec2( 0.0, -d.y)).rgb
    ) * 0.25;
    vec3 diff = col - blur;
    // Soft halo clamp to avoid harsh white ringing
    diff = clamp(diff, vec3(-0.14), vec3(0.14));
    col = clamp(col + diff * (uSharpen * 1.85), 0.0, 1.0);
  }

  // 2. Post-Crop Radial Vignette (-1 darkens corners, +1 brightens corners)
  if (abs(uVignette) > 0.005) {
    vec2 p = (fullUv - 0.5) * vec2(max(uOutAspect, 1.0), max(1.0 / max(uOutAspect, 1e-4), 1.0));
    float dist = length(p);
    float vigMask = smoothstep(0.28, 0.92, dist);
    if (uVignette < 0.0) {
      col *= 1.0 + uVignette * 0.78 * vigMask;
    } else {
      col = mix(col, vec3(1.0), uVignette * 0.58 * vigMask);
    }
  }

  // 3. Organic Luminance-Weighted Film Grain (static pixel seed = zero flicker)
  if (uGrain > 0.005) {
    vec2 seedPx = floor(gl_FragCoord.xy + uTilePixelOffset);
    float n1 = hash12(seedPx);
    float n2 = hash12(seedPx + vec2(17.3, 41.9));
    float noise = (n1 + n2 - 1.0); // triangular distribution in [-1, 1]
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float midWeight = 0.45 + 0.55 * (4.0 * lum * (1.0 - lum));
    col = clamp(col + vec3(noise * uGrain * 0.14 * midWeight), 0.0, 1.0);
  }

  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// ----------------------------------------------------------------------------
// BYPASS OUTPUT: Renders untouched Original Image (aligned with crop/flip/rot)
// ----------------------------------------------------------------------------
export const BYPASS_OUTPUT_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uBaseTex;
uniform float uSrcAspect;
uniform vec4 uCropRect;
uniform float uRotationRad;
uniform vec2 uFlip;
uniform int uQuarterTurns;
uniform vec4 uTileRect;

vec2 orientToSource(vec2 o) {
  if (uQuarterTurns == 1) return vec2(o.y, 1.0 - o.x);
  if (uQuarterTurns == 2) return vec2(1.0 - o.x, 1.0 - o.y);
  if (uQuarterTurns == 3) return vec2(1.0 - o.y, o.x);
  return o;
}

void main() {
  vec4 tile = (uTileRect.z > 0.0 && uTileRect.w > 0.0) ? uTileRect : vec4(0.0, 0.0, 1.0, 1.0);
  vec2 fullUv = tile.xy + vUv * tile.zw;
  vec2 o = uCropRect.xy + fullUv * uCropRect.zw;
  vec2 center = uCropRect.xy + uCropRect.zw * 0.5;
  if (abs(uRotationRad) > 1e-4) {
    vec2 d = o - center;
    d.x *= uSrcAspect;
    float c = cos(-uRotationRad);
    float s = sin(-uRotationRad);
    vec2 r = vec2(d.x * c - d.y * s, d.x * s + d.y * c);
    r.x /= max(uSrcAspect, 1e-4);
    o = center + r;
  }
  if (uFlip.x > 0.5) o.x = 1.0 - o.x;
  if (uFlip.y > 0.5) o.y = 1.0 - o.y;
  vec2 srcUv = orientToSource(o);

  if (srcUv.x < 0.0 || srcUv.x > 1.0 || srcUv.y < 0.0 || srcUv.y > 1.0) {
    fragColor = vec4(0.055, 0.059, 0.071, 1.0);
    return;
  }

  fragColor = vec4(texture(uBaseTex, srcUv).rgb, 1.0);
}
`;
