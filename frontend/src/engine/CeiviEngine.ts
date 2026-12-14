import { fetchAuthorizedBlob } from '../api/accountClient';
import { getLutStripForStyle } from '../presets/lutBakery';
import {
  HSL_COLORS,
  LUT_STRIP_HEIGHT,
  LUT_STRIP_WIDTH,
  createDefaultRecipe,
  resolvePortraitForFace,
  type ColorSettings,
  type CropRect,
  type EditRecipe,
  type LocalMaskItem,
  type LocalMaskType,
  type PhotoAiAssets,
} from '../types/recipe';
import {
  buildCurveLut256,
  composeDualLutStripsRgba,
  composeLutStripsRgba,
  composeTriLutStripsRgba,
  createIdentityLutStripRgba,
  isIdentityCurve,
} from './curveMath';
import {
  LIQUIFY_GRID_SIZE,
  createBaseLiquifyMesh,
  fillInverseMaskUvBuffer,
  hasActiveBodyOrManualLiquify,
  updateLiquifyMeshPositions,
  type LiquifyMeshGeometry,
} from './liquifyMesh';
import {
  computeMakeupSignature,
  renderMakeupLayers,
  type MakeupLayerBuffers,
} from './makeupLayer';
import {
  BYPASS_OUTPUT_FRAG,
  LIQUIFY_FBO_VERT,
  PASS1_FRAG,
  PASS2_FRAG,
  PASS3_BG_FRAG,
  PASS3_FG_LIQUIFY_FRAG,
  PASS4_COLOR_FRAG,
  PASS5_OUTPUT_FRAG,
  QUAD_FBO_VERT,
  SCREEN_OUTPUT_VERT,
} from './shaders';

export interface RenderOptions {
  /** Render clean original photo (aligned with crop/flip/rotation) for Before/After comparison */
  bypassEdits?: boolean;
  /** Sample untouched pre-clarity original texture as uBaseTex (for Split Compare against pre-clarity steps) */
  useOriginalBase?: boolean;
  /** Render semi-transparent ruby mask visualization overlay */
  showMaskOverlay?: boolean;
  /** Optional target mask id (a LocalMaskItem.id, or 'person' / 'skin') when showMaskOverlay is true */
  activeMaskId?: string | null;
  /** Ignore recipe.geometry.crop during interactive crop framing */
  ignoreCrop?: boolean;
}

export interface EngineOptions {
  /** Maximum working texture edge for interactive 60fps preview (default 1600; 0 = full original) */
  maxPreviewEdge?: number;
  /** Optional callback invoked right after every completed GPU frame */
  onRender?: (canvas: HTMLCanvasElement) => void;
  /** Optional callback invoked when the browser loses the WebGL2 context */
  onContextLost?: () => void;
  /** Optional callback invoked after the WebGL2 context and textures are restored */
  onContextRestored?: () => void;
  /** Optional callback invoked when async texture/LUT/mask loading state toggles */
  onPendingAssetsChange?: (pending: boolean) => void;
}

export interface EngineCapabilities {
  webgl2: boolean;
  floatFbo: boolean;
  fboFormat: 'RGBA16F' | 'RGBA8';
  maxTextureSize: number;
  renderer: string;
}

interface FboTarget {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture;
  width: number;
  height: number;
}

interface ProgramBundle {
  program: WebGLProgram;
  uniforms: Map<string, WebGLUniformLocation | null>;
}

interface CachedTextureEntry {
  tex: WebGLTexture;
  width: number;
  height: number;
  url: string;
}

const LOCAL_MASK_TYPE_CODE: Record<LocalMaskType, number> = {
  person: 0,
  skin: 1,
  hair: 2,
  clothes: 3,
  background: 4,
  eyes: 5,
  lips: 6,
  linear: 7,
  radial: 8,
  brush: 9,
};

function parseHexColor01(hex: string): [number, number, number] {
  const clean = (hex || '#4B89DC').replace('#', '').trim();
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16) / 255,
      parseInt(clean[1] + clean[1], 16) / 255,
      parseInt(clean[2] + clean[2], 16) / 255,
    ];
  }
  if (clean.length >= 6) {
    return [
      parseInt(clean.slice(0, 2), 16) / 255,
      parseInt(clean.slice(2, 4), 16) / 255,
      parseInt(clean.slice(4, 6), 16) / 255,
    ];
  }
  return [0.294, 0.537, 0.863];
}

function decodeImageFromUrl(url: string, revokeOnDone = false): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (!url.startsWith('data:') && !url.startsWith('blob:')) {
      img.crossOrigin = 'anonymous';
    }
    img.decoding = 'async';
    img.onload = () => {
      if (revokeOnDone) {
        try {
          URL.revokeObjectURL(url);
        } catch {
          /* ignore */
        }
      }
      resolve(img);
    };
    img.onerror = () => {
      if (revokeOnDone) {
        try {
          URL.revokeObjectURL(url);
        } catch {
          /* ignore */
        }
      }
      reject(new Error(`Failed to load image: ${url.slice(0, 120)}`));
    };
    img.src = url;
  });
}

async function loadHtmlImage(url: string): Promise<HTMLImageElement> {
  const needsAuthFetch =
    !url.startsWith('data:') &&
    !url.startsWith('blob:') &&
    (url.startsWith('/api/') || url.includes('/api/tasks/') || url.includes('/api/cache/'));
  if (needsAuthFetch && typeof fetch === 'function' && typeof URL?.createObjectURL === 'function') {
    const blob = await fetchAuthorizedBlob(url);
    const objUrl = URL.createObjectURL(blob);
    return decodeImageFromUrl(objUrl, true);
  }
  return decodeImageFromUrl(url, false);
}

/**
 * Pure helper for White Balance Eyedropper (`W`):
 * Converts a sampled neutral-gray RGB pixel (0..255) into neutralizing `temp` and `tint` (-100..100).
 */
export function computeWhiteBalanceFromRgb(
  r: number,
  g: number,
  b: number
): { temp: number; tint: number } {
  const safeR = Math.max(1, r);
  const safeG = Math.max(1, g);
  const safeB = Math.max(1, b);
  const avg = (safeR + safeG + safeB) / 3;
  // If sample is too blue (B > R), increase temp (+warm); if too yellow (R > B), decrease temp (-cool)
  const tempRaw = ((safeB - safeR) / avg) * 145;
  // If sample is too green (G > avg(R,B)), push tint positive (+magenta); if magenta, push negative (-green)
  const tintRaw = ((safeG - 0.5 * (safeR + safeB)) / avg) * 165;

  return {
    temp: Math.round(Math.max(-100, Math.min(100, tempRaw))),
    tint: Math.round(Math.max(-100, Math.min(100, tintRaw))),
  };
}

/**
 * High-compatibility 60fps Non-Destructive WebGL2 Image Rendering Engine for Ceivi Studio (曦微影像).
 * Automatically negotiates RGBA16F floating-point FBOs with zero-crash fallback to RGBA8 on SwiftShader.
 */
export class CeiviEngine {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private maxPreviewEdge: number;
  private onRender?: (canvas: HTMLCanvasElement) => void;
  private onContextLost?: () => void;
  private onContextRestored?: () => void;
  private onPendingAssetsChange?: (pending: boolean) => void;
  private disposed = false;
  private contextLost = false;

  // Capabilities & FBO format
  private floatFboSupported = false;
  private fboInternalFormat!: number;
  private fboType!: number;
  private maxTextureSize = 4096;
  private rendererName = 'WebGL2';

  // Shader programs
  private progPass1!: ProgramBundle;
  private progPass2!: ProgramBundle;
  private progPass3Bg!: ProgramBundle;
  private progPass3Fg!: ProgramBundle;
  private progPass4!: ProgramBundle;
  private progPass5!: ProgramBundle;
  private progBypass!: ProgramBundle;

  // Geometry buffers
  private quadVao!: WebGLVertexArrayObject;
  private quadVbo!: WebGLBuffer;
  private liquifyMesh!: LiquifyMeshGeometry;
  private liquifyVao!: WebGLVertexArrayObject;
  private liquifyPosVbo!: WebGLBuffer;
  private liquifyUvVbo!: WebGLBuffer;
  private liquifyEbo!: WebGLBuffer;

  // FBO pool (allocated to working resolution)
  private fbo1: FboTarget | null = null;
  private fbo2: FboTarget | null = null;
  private fboBg: FboTarget | null = null;
  private fbo3: FboTarget | null = null;
  private fbo4: FboTarget | null = null;
  private workWidth = 0;
  private workHeight = 0;
  private naturalWidth = 0;
  private naturalHeight = 0;

  // Placeholder textures (ensure every bound sampler is always valid)
  private blackTex!: WebGLTexture;
  private neutralGrayTex!: WebGLTexture;
  private identityLutTex!: WebGLTexture;
  private curveTex!: WebGLTexture;
  private makeupColorTex!: WebGLTexture;
  private makeupLightTex!: WebGLTexture;
  private maskPackATex!: WebGLTexture;
  private maskPackBTex!: WebGLTexture;
  private maskPackCTex!: WebGLTexture;
  private brushMasksTex!: WebGLTexture;
  private warpMaskUvTex!: WebGLTexture;
  private warpMaskUvBuf = new Uint8Array((LIQUIFY_GRID_SIZE + 1) * (LIQUIFY_GRID_SIZE + 1) * 4);
  private hasActiveWarpMaskUv = false;

  // Source image texture & CPU readback cache (for eyedropper)
  private baseTex: WebGLTexture | null = null;
  private currentImageUrl: string | null = null;
  private pendingImageUrl: string | null = null;
  private imageGen = 0;
  private originalReadbackCanvas: HTMLCanvasElement | null = null;

  // Dedicated untouched pre-clarity original texture so Before/After & Split Compare always show true original
  private originalTex: WebGLTexture | null = null;
  private originalTexUrl: string | null = null;
  private originalTexGen = 0;

  // Reusable URL -> WebGLTexture cache (for deltas, LUTs, bg images, erase mask, etc.)
  private textureCache = new Map<string, CachedTextureEntry>();
  private loadingPromises = new Map<string, Promise<CachedTextureEntry | null>>();
  // Cached 1089x33 RGBA strips for CPU-side Option A 3D LUT composition (L_style o L_ai)
  private lutStripRgbaCache = new Map<string, Uint8ClampedArray>();
  private composedLutTex: WebGLTexture | null = null;
  private composedLutSig = '';

  // Current AI assets & race-free packed mask state
  private aiAssets: PhotoAiAssets | null = null;
  private maskPackGen = 0;
  private committedMaskPackSignature = '';
  private inflightMaskPackSignature = '';
  private inflightMaskPackPromise: Promise<void> | null = null;
  private hasPackedMasks = false;
  private hasPersonMask = false;
  private hasWrinkleMasks = false;
  private teethMaskUrl: string | null = null;

  // Makeup Canvas2D buffers & signature
  private makeupBuffers: MakeupLayerBuffers | null = null;
  private makeupSignature = '';
  private hasMakeupContent = false;

  // Curve signature & race-free Brush mask pack state
  private curveSignature = '';
  private curveIsActive = false;
  private brushPackGen = 0;
  private committedBrushSignature = '';
  private inflightBrushSignature = '';
  private brushMaskChannels = new Map<string, number>();

  // Active recipe, options & rAF scheduling
  private recipe: EditRecipe = createDefaultRecipe();
  private renderOptions: RenderOptions = {};
  private rafId: number | null = null;
  private pendingTasks = new Set<Promise<unknown>>();

  // Scratch 2D canvas for mask channel packing
  private maskScratchCanvas: HTMLCanvasElement | null = null;
  private maskScratchCtx: CanvasRenderingContext2D | null = null;

  private readonly handleContextLost = (e: Event): void => {
    e.preventDefault();
    if (this.disposed) return;
    this.contextLost = true;
    if (this.rafId !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    // Clear invalidated GPU handles without calling gl.delete* on a lost context
    this.fbo1 = null;
    this.fbo2 = null;
    this.fboBg = null;
    this.fbo3 = null;
    this.fbo4 = null;
    this.baseTex = null;
    this.originalTex = null;
    this.composedLutTex = null;
    this.composedLutSig = '';
    this.textureCache.clear();
    this.lutStripRgbaCache.clear();
    this.loadingPromises.clear();
    this.maskPackGen++;
    this.committedMaskPackSignature = '';
    this.inflightMaskPackSignature = '';
    this.inflightMaskPackPromise = null;
    this.hasPackedMasks = false;
    this.hasPersonMask = false;
    this.hasWrinkleMasks = false;
    this.brushPackGen++;
    this.committedBrushSignature = '';
    this.inflightBrushSignature = '';
    this.curveSignature = '';
    this.makeupSignature = '';
    this.onContextLost?.();
  };

  private readonly handleContextRestored = (): void => {
    if (this.disposed) return;
    this.contextLost = false;
    try {
      this.initGpuResources();
      if (this.originalReadbackCanvas && this.workWidth > 0 && this.workHeight > 0) {
        this.baseTex = this.uploadImageTexture(this.originalReadbackCanvas, true);
        const w = this.workWidth;
        const h = this.workHeight;
        this.workWidth = 0;
        this.workHeight = 0;
        this.ensureFbos(w, h);
      } else if (this.currentImageUrl) {
        const url = this.currentImageUrl;
        this.currentImageUrl = null;
        void this.loadImage(url);
      }
      if (this.originalTexUrl) {
        const origUrl = this.originalTexUrl;
        this.originalTexUrl = null;
        void this.loadOriginalImage(origUrl);
      }
      if (this.aiAssets) {
        void this.setAiAssets(this.aiAssets);
      }
      this.preloadRecipeTextures(this.recipe);
      this.scheduleRender();
      this.onContextRestored?.();
    } catch (err) {
      console.error('[CeiviEngine] Failed to restore WebGL2 context', err);
    }
  };

  constructor(canvas: HTMLCanvasElement, options: EngineOptions = {}) {
    this.canvas = canvas;
    this.maxPreviewEdge = options.maxPreviewEdge ?? 1600;
    this.onRender = options.onRender;
    this.onContextLost = options.onContextLost;
    this.onContextRestored = options.onContextRestored;
    this.onPendingAssetsChange = options.onPendingAssetsChange;

    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
      premultipliedAlpha: false,
      powerPreference: 'high-performance',
    });

    if (!gl) {
      throw new Error('CeiviEngine requires WebGL2 support, which is unavailable in this browser.');
    }

    this.gl = gl;
    this.initGpuResources();

    canvas.addEventListener('webglcontextlost', this.handleContextLost, false);
    canvas.addEventListener('webglcontextrestored', this.handleContextRestored, false);
  }

  private initGpuResources(): void {
    const gl = this.gl;
    this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;

    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    if (dbg) {
      this.rendererName = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || 'WebGL2');
    }

    // Negotiate RGBA16F floating-point FBO with rock-solid RGBA8 fallback (anti-blackscreen for SwiftShader!)
    const { supported, internalFormat, type } = this.detectFloatFboSupport();
    this.floatFboSupported = supported;
    this.fboInternalFormat = internalFormat;
    this.fboType = type;

    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);

    // Compile all 7 shader programs
    this.progPass1 = this.createProgramBundle(QUAD_FBO_VERT, PASS1_FRAG, 'PASS1');
    this.progPass2 = this.createProgramBundle(QUAD_FBO_VERT, PASS2_FRAG, 'PASS2');
    this.progPass3Bg = this.createProgramBundle(QUAD_FBO_VERT, PASS3_BG_FRAG, 'PASS3_BG');
    this.progPass3Fg = this.createProgramBundle(LIQUIFY_FBO_VERT, PASS3_FG_LIQUIFY_FRAG, 'PASS3_FG');
    this.progPass4 = this.createProgramBundle(QUAD_FBO_VERT, PASS4_COLOR_FRAG, 'PASS4_COLOR');
    this.progPass5 = this.createProgramBundle(SCREEN_OUTPUT_VERT, PASS5_OUTPUT_FRAG, 'PASS5_OUTPUT');
    this.progBypass = this.createProgramBundle(SCREEN_OUTPUT_VERT, BYPASS_OUTPUT_FRAG, 'BYPASS');

    // Create fullscreen quad VAO
    const quadData = new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]);
    this.quadVao = gl.createVertexArray()!;
    this.quadVbo = gl.createBuffer()!;
    gl.bindVertexArray(this.quadVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.bufferData(gl.ARRAY_BUFFER, quadData, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    // Create 64x64 dynamic liquify mesh VAO
    this.liquifyMesh = createBaseLiquifyMesh(LIQUIFY_GRID_SIZE);
    this.liquifyVao = gl.createVertexArray()!;
    this.liquifyPosVbo = gl.createBuffer()!;
    this.liquifyUvVbo = gl.createBuffer()!;
    this.liquifyEbo = gl.createBuffer()!;

    gl.bindVertexArray(this.liquifyVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.liquifyPosVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.liquifyMesh.positions, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.liquifyUvVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.liquifyMesh.uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.liquifyEbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.liquifyMesh.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    // Create default/placeholder textures
    this.blackTex = this.createSolidTexture(0, 0, 0, 0);
    this.neutralGrayTex = this.createSolidTexture(128, 128, 128, 255);
    this.identityLutTex = this.createRgbaTexture(
      LUT_STRIP_WIDTH,
      LUT_STRIP_HEIGHT,
      createIdentityLutStripRgba()
    );
    this.composedLutTex = this.createRgbaTexture(
      LUT_STRIP_WIDTH,
      LUT_STRIP_HEIGHT,
      createIdentityLutStripRgba()
    );
    this.composedLutSig = '';
    this.curveTex = this.createRgbaTexture(
      256,
      1,
      buildCurveLut256(this.recipe.color.curve)
    );
    this.makeupColorTex = this.createSolidTexture(0, 0, 0, 0);
    this.makeupLightTex = this.createSolidTexture(0, 0, 0, 255);
    this.maskPackATex = this.createSolidTexture(0, 0, 0, 0);
    this.maskPackBTex = this.createSolidTexture(0, 0, 0, 0);
    this.maskPackCTex = this.createSolidTexture(0, 0, 0, 0);
    this.brushMasksTex = this.createSolidTexture(0, 0, 0, 0);
    this.warpMaskUvTex = this.createSolidTexture(128, 128, 0, 255);
  }

  public isContextLost(): boolean {
    return this.contextLost || (typeof this.gl.isContextLost === 'function' && this.gl.isContextLost());
  }

  public getCapabilities(): EngineCapabilities {
    return {
      webgl2: true,
      floatFbo: this.floatFboSupported,
      fboFormat: this.floatFboSupported ? 'RGBA16F' : 'RGBA8',
      maxTextureSize: this.maxTextureSize,
      renderer: this.rendererName,
    };
  }

  public getImageSize(): { width: number; height: number } {
    return { width: this.workWidth, height: this.workHeight };
  }

  public getNaturalImageSize(): { width: number; height: number } {
    return { width: this.naturalWidth, height: this.naturalHeight };
  }

  public getMaskState(): {
    hasPackedMasks: boolean;
    hasPersonMask: boolean;
    hasWrinkleMasks: boolean;
    committedMaskPackSignature: string;
    inflightMaskPackSignature: string;
  } {
    return {
      hasPackedMasks: this.hasPackedMasks,
      hasPersonMask: this.hasPersonMask,
      hasWrinkleMasks: this.hasWrinkleMasks,
      committedMaskPackSignature: this.committedMaskPackSignature,
      inflightMaskPackSignature: this.inflightMaskPackSignature,
    };
  }

  /**
   * Immediately clear packed semantic mask flags, signatures, and GPU mask textures
   * so switching photos never briefly displays or retains the previous photo's masks.
   */
  private resetPackedMasks(): void {
    this.maskPackGen++;
    this.committedMaskPackSignature = '';
    this.inflightMaskPackSignature = '';
    this.inflightMaskPackPromise = null;
    this.hasPackedMasks = false;
    this.hasPersonMask = false;
    this.hasWrinkleMasks = false;
    this.teethMaskUrl = null;
    if (!this.isContextLost()) {
      const empty = new Uint8Array([0, 0, 0, 0]);
      this.uploadRgbaBytes(this.maskPackATex, 1, 1, empty);
      this.uploadRgbaBytes(this.maskPackBTex, 1, 1, empty);
      this.uploadRgbaBytes(this.maskPackCTex, 1, 1, empty);
    }
  }

  /**
   * Load and upload the primary photo to GPU, resizing FBOs cleanly.
   * Pass `preserveMasks: true` when swapping proxy resolution/clarity for the SAME photo
   * so already-packed semantic masks remain bound without requiring a re-pack.
   */
  public async loadImage(
    url: string,
    opts?: { maxEdge?: number; preserveMasks?: boolean }
  ): Promise<{ width: number; height: number }> {
    if (this.disposed) return { width: 0, height: 0 };
    if (
      url === this.currentImageUrl &&
      !this.pendingImageUrl &&
      this.baseTex &&
      this.workWidth > 0 &&
      opts?.maxEdge === undefined
    ) {
      return { width: this.workWidth, height: this.workHeight };
    }

    // Switching to a genuinely different photo: invalidate old masks synchronously
    // BEFORE awaiting image download so stale masks from the previous photo never bleed through,
    // while allowing a concurrent setAiAssets(newPhoto) to proceed without being cancelled.
    const isNewPhoto = url !== this.currentImageUrl && url !== this.pendingImageUrl;
    if (isNewPhoto && !opts?.preserveMasks) {
      this.pendingImageUrl = url;
      this.resetPackedMasks();
      this.makeupSignature = '';
      this.hasMakeupContent = false;
      this.clearOriginalTexture();
    } else if (isNewPhoto) {
      this.pendingImageUrl = url;
    }

    const myGen = ++this.imageGen;
    let img: HTMLImageElement;
    try {
      img = await loadHtmlImage(url);
    } finally {
      if (this.pendingImageUrl === url && myGen === this.imageGen) {
        this.pendingImageUrl = null;
      }
    }
    if (this.disposed || myGen !== this.imageGen) {
      return { width: this.workWidth, height: this.workHeight };
    }

    const natW = img.naturalWidth || img.width || 1;
    const natH = img.naturalHeight || img.height || 1;
    this.naturalWidth = natW;
    this.naturalHeight = natH;
    this.currentImageUrl = url;

    const maxEdge = opts?.maxEdge !== undefined ? opts.maxEdge : this.maxPreviewEdge;
    const cap = maxEdge > 0 ? Math.min(maxEdge, this.maxTextureSize) : this.maxTextureSize;
    const scale = Math.min(1, cap / Math.max(natW, natH));
    const targetW = Math.max(1, Math.round(natW * scale));
    const targetH = Math.max(1, Math.round(natH * scale));

    // Prepare upload source (downsample via 2D canvas if needed, also keeps crisp readback for WB picker)
    let uploadSource: TexImageSource = img;
    if (typeof document !== 'undefined') {
      const c = this.originalReadbackCanvas ?? document.createElement('canvas');
      c.width = targetW;
      c.height = targetH;
      const ctx = c.getContext('2d', { willReadFrequently: true });
      if (ctx) {
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(img, 0, 0, targetW, targetH);
        this.originalReadbackCanvas = c;
        uploadSource = c;
      }
    }

    if (this.isContextLost()) {
      this.workWidth = targetW;
      this.workHeight = targetH;
      return { width: targetW, height: targetH };
    }

    const gl = this.gl;
    if (this.baseTex) {
      gl.deleteTexture(this.baseTex);
    }
    this.baseTex = this.uploadImageTexture(uploadSource, true);
    this.ensureFbos(targetW, targetH);

    // Invalidate makeup signature when image dimensions change
    this.makeupSignature = '';
    this.scheduleRender();

    return { width: targetW, height: targetH };
  }

  private clearOriginalTexture(): void {
    this.originalTexGen++;
    this.originalTexUrl = null;
    if (this.originalTex && !this.isContextLost()) {
      this.gl.deleteTexture(this.originalTex);
    }
    this.originalTex = null;
  }

  /**
   * Keep the untouched pre-clarity original photo uploaded in a separate GPU texture so
   * `bypassEdits` (Before/After compare) and pre-clarity split-screen compare always render
   * the genuine original pixels in 0ms even while PASS 0 AI 超清 is active.
   */
  public async loadOriginalImage(url: string | null): Promise<void> {
    if (this.disposed) return;
    if (!url || url === this.currentImageUrl) {
      if (this.originalTex || this.originalTexUrl) {
        this.clearOriginalTexture();
      }
      return;
    }
    if (url === this.originalTexUrl && this.originalTex) {
      return;
    }
    const myGen = ++this.originalTexGen;
    const task = (async () => {
      let img: HTMLImageElement;
      try {
        img = await loadHtmlImage(url);
      } catch {
        return;
      }
      if (this.disposed || myGen !== this.originalTexGen) return;

      const natW = img.naturalWidth || img.width || 1;
      const natH = img.naturalHeight || img.height || 1;
      const cap = this.maxPreviewEdge > 0 ? Math.min(this.maxPreviewEdge, this.maxTextureSize) : this.maxTextureSize;
      const scale = Math.min(1, cap / Math.max(natW, natH));
      const targetW = Math.max(1, Math.round(natW * scale));
      const targetH = Math.max(1, Math.round(natH * scale));

      let uploadSource: TexImageSource = img;
      if (typeof document !== 'undefined' && (targetW !== natW || targetH !== natH)) {
        const c = document.createElement('canvas');
        c.width = targetW;
        c.height = targetH;
        const ctx = c.getContext('2d');
        if (ctx) {
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = 'high';
          ctx.drawImage(img, 0, 0, targetW, targetH);
          uploadSource = c;
        }
      }

      if (this.isContextLost()) {
        this.originalTexUrl = url;
        return;
      }
      if (this.originalTex) {
        this.gl.deleteTexture(this.originalTex);
      }
      this.originalTex = this.uploadImageTexture(uploadSource, true);
      this.originalTexUrl = url;
      if (this.renderOptions.bypassEdits || this.renderOptions.useOriginalBase) {
        this.scheduleRender();
      }
    })();
    this.trackTask(task);
    await task;
  }

  /**
   * Inject or update asynchronous AI analysis assets (masks, deltas, cleanBgPlate, faces, pose).
   * Race-free: never commits `committedMaskPackSignature` before GPU upload completes, and
   * reuses an identical in-flight mask pack instead of cancelling it on duplicate calls.
   */
  public async setAiAssets(assets: PhotoAiAssets | null): Promise<void> {
    if (this.disposed) return;

    this.aiAssets = assets;
    if (this.isContextLost()) return;

    if (!assets) {
      this.resetPackedMasks();
      this.makeupSignature = '';
      this.scheduleRender();
      return;
    }

    const masks = assets.masks || {};
    const personUrl = assets.alphaMatteUrl || masks.person || '';
    const sigParts = [
      personUrl,
      masks.faceSkin || '',
      masks.skin || masks.bodySkin || '',
      masks.hair || '',
      masks.clothes || '',
      masks.background || '',
      masks.eyes || '',
      masks.lips || '',
      masks.undereye || '',
      masks.nasolabial || '',
      masks.forehead || '',
      masks.neck || '',
      masks.teeth || '',
    ];
    const hasAnyMaskUrl = sigParts.some((u) => u.length > 0);
    const newMaskSig = hasAnyMaskUrl ? sigParts.join('|') : '';
    this.teethMaskUrl = masks.teeth || null;

    const tasks: Array<Promise<unknown>> = [];

    // 1. Pack semantic masks into RGBA maskPackA/B/C cleanly without race drops
    if (!hasAnyMaskUrl) {
      if (
        this.hasPackedMasks ||
        this.committedMaskPackSignature !== '' ||
        this.inflightMaskPackSignature !== ''
      ) {
        this.resetPackedMasks();
      }
    } else if (newMaskSig === this.committedMaskPackSignature && this.hasPackedMasks) {
      // Exact masks are already uploaded to GPU; nothing to repack.
    } else if (
      newMaskSig === this.inflightMaskPackSignature &&
      this.inflightMaskPackPromise
    ) {
      // Exact same mask batch is already in-flight — join it instead of cancelling it!
      tasks.push(this.inflightMaskPackPromise);
    } else {
      const myMaskGen = ++this.maskPackGen;
      // Clear stale masks immediately while the new batch downloads
      this.hasPackedMasks = false;
      this.hasPersonMask = false;
      this.hasWrinkleMasks = false;
      this.committedMaskPackSignature = '';
      this.inflightMaskPackSignature = newMaskSig;

      const packTask = this.packSemanticMasks(assets, myMaskGen, newMaskSig).finally(() => {
        if (this.inflightMaskPackPromise === packTask) {
          this.inflightMaskPackPromise = null;
          this.inflightMaskPackSignature = '';
        }
      });
      this.inflightMaskPackPromise = packTask;
      this.trackTask(packTask);
      tasks.push(packTask);
    }

    // 2. Preload all Delta / Plate / Matting RGB textures in parallel
    const textureUrls = [
      assets.neutralGrayDelta,
      assets.blemishDelta,
      assets.wrinkleDelta,
      assets.cleanBgPlate,
      assets.decontaminatedFgUrl,
      assets.clothDelta,
      assets.pureBgDelta,
      assets.enhanceDelta,
      masks.teeth,
    ].filter((u): u is string => Boolean(u));

    for (const url of textureUrls) {
      const t = this.ensureCachedTexture(url).then((entry) => {
        if (entry && !this.disposed && this.aiAssets === assets) {
          this.scheduleRender();
        }
      });
      this.trackTask(t);
      tasks.push(t);
    }

    // Trigger immediate re-render for updated faces/pose (liquify + makeup) even before all PNGs finish
    this.makeupSignature = '';
    this.scheduleRender();

    await Promise.all(tasks);
  }

  /**
   * Update active EditRecipe & render options, kick off any newly referenced dynamic textures
   * (3D LUTs, custom/preset background, erase/inpaint/brush masks), and schedule a coalesced 60fps frame.
   */
  public setRecipe(recipe: EditRecipe, options?: RenderOptions): void {
    this.recipe = recipe;
    if (options) {
      this.renderOptions = { ...options };
    }
    this.preloadRecipeTextures(recipe);
    this.scheduleRender();
  }

  /**
   * Schedule a coalesced requestAnimationFrame render (safe to call on every slider tick).
   */
  public scheduleRender(recipe?: EditRecipe, options?: RenderOptions): void {
    if (this.disposed) return;
    if (recipe) {
      this.recipe = recipe;
      if (!this.isContextLost()) this.preloadRecipeTextures(recipe);
    }
    if (options) {
      this.renderOptions = { ...options };
    }
    if (this.isContextLost()) return;
    if (this.rafId !== null) return;
    if (typeof requestAnimationFrame === 'function') {
      this.rafId = requestAnimationFrame(() => {
        this.rafId = null;
        if (!this.disposed && !this.isContextLost()) {
          this.renderNow();
        }
      });
    } else {
      this.renderNow();
    }
  }

  /**
   * Wait until all pending async texture loads (masks, deltas, LUTs, backgrounds, brushes) have completed.
   * Used by `exporter.ts` to ensure full-resolution export has every asset ready.
   */
  public async waitForPendingAssets(): Promise<void> {
    while (this.pendingTasks.size > 0) {
      await Promise.allSettled(Array.from(this.pendingTasks));
    }
  }

  /**
   * Sample a pixel [R, G, B] (0..255) at normalized image coordinate (normX, normY) in [0..1].
   * `fromOriginal = true` samples the untouched photo (ideal for White Balance Eyedropper `W`).
   */
  public samplePixel(
    normX: number,
    normY: number,
    fromOriginal: boolean = true
  ): [number, number, number] {
    const x01 = Math.max(0, Math.min(1, normX));
    const y01 = Math.max(0, Math.min(1, normY));

    if (fromOriginal && this.originalReadbackCanvas) {
      const c = this.originalReadbackCanvas;
      const ctx = c.getContext('2d', { willReadFrequently: true });
      if (ctx) {
        const px = Math.min(c.width - 1, Math.max(0, Math.floor(x01 * c.width)));
        const py = Math.min(c.height - 1, Math.max(0, Math.floor(y01 * c.height)));
        // Average a 3x3 patch to avoid noise spikes on single pixels
        const sx = Math.max(0, px - 1);
        const sy = Math.max(0, py - 1);
        const sw = Math.min(c.width - sx, 3);
        const sh = Math.min(c.height - sy, 3);
        const data = ctx.getImageData(sx, sy, sw, sh).data;
        let r = 0;
        let g = 0;
        let b = 0;
        const count = sw * sh;
        for (let i = 0; i < data.length; i += 4) {
          r += data[i];
          g += data[i + 1];
          b += data[i + 2];
        }
        return [Math.round(r / count), Math.round(g / count), Math.round(b / count)];
      }
    }

    // Fallback: read directly from WebGL screen framebuffer (note gl.readPixels y=0 is bottom!)
    const gl = this.gl;
    const w = this.canvas.width;
    const h = this.canvas.height;
    if (w <= 0 || h <= 0) return [128, 128, 128];
    const px = Math.min(w - 1, Math.max(0, Math.floor(x01 * w)));
    const py = Math.min(h - 1, Math.max(0, Math.floor((1 - y01) * h)));
    const buf = new Uint8Array(4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.readPixels(px, py, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, buf);
    return [buf[0], buf[1], buf[2]];
  }

  /**
   * Synchronously execute the complete non-destructive WebGL2 rendering pipeline onto `this.canvas`.
   */
  public renderNow(recipe?: EditRecipe, options?: RenderOptions): void {
    if (this.disposed || this.isContextLost()) return;
    if (recipe) {
      this.recipe = recipe;
      this.preloadRecipeTextures(recipe);
    }
    if (options) {
      this.renderOptions = { ...options };
    }

    if (!this.baseTex || this.workWidth <= 0 || this.workHeight <= 0) return;
    if (!this.fbo1 || !this.fbo2 || !this.fboBg || !this.fbo3 || !this.fbo4) return;

    const gl = this.gl;
    const r = this.recipe;
    const opts = this.renderOptions;
    const frame = this.computeOutputFrame(r, opts);

    if (this.canvas.width !== frame.outW || this.canvas.height !== frame.outH) {
      this.canvas.width = frame.outW;
      this.canvas.height = frame.outH;
    }

    // Fast path: Bypass edits (Before/After original comparison — always binds true pre-clarity originalTex!)
    if (opts.bypassEdits) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, frame.outW, frame.outH);
      gl.disable(gl.BLEND);
      this.useProgram(this.progBypass);
      this.bindTex(0, this.originalTex ?? this.baseTex, this.progBypass, 'uBaseTex');
      this.set1f(this.progBypass, 'uSrcAspect', frame.frameAspect);
      this.set4f(this.progBypass, 'uCropRect', frame.crop.x, frame.crop.y, frame.crop.w, frame.crop.h);
      this.set1f(this.progBypass, 'uRotationRad', frame.rotRad);
      this.set2f(this.progBypass, 'uFlip', r.geometry.flipH ? 1 : 0, r.geometry.flipV ? 1 : 0);
      this.set1i(this.progBypass, 'uQuarterTurns', frame.quarterTurns);
      this.set4f(this.progBypass, 'uTileRect', 0, 0, 1, 1);
      this.drawFullscreenQuad();
      this.onRender?.(this.canvas);
      return;
    }

    this.runIntermediatePasses(r, opts, frame.srcAspect);
    this.drawPass5(r, frame, frame.outW, frame.outH, 0, 0, frame.outW, frame.outH);
    this.onRender?.(this.canvas);
  }

  /**
   * Run PASS1..PASS4 once into internal FBOs so an exporter can stream arbitrarily large
   * full-resolution output tiles via `renderPass5Tile` without allocating a huge drawingBuffer.
   */
  public preparePassesForExport(
    recipe?: EditRecipe,
    options?: RenderOptions
  ): { outW: number; outH: number } | null {
    if (this.disposed || this.isContextLost()) return null;
    if (recipe) {
      this.recipe = recipe;
      this.preloadRecipeTextures(recipe);
    }
    if (options) {
      this.renderOptions = { ...options };
    }
    if (!this.baseTex || this.workWidth <= 0 || this.workHeight <= 0) return null;
    if (!this.fbo1 || !this.fbo2 || !this.fboBg || !this.fbo3 || !this.fbo4) return null;

    const frame = this.computeOutputFrame(this.recipe, this.renderOptions);
    this.runIntermediatePasses(this.recipe, this.renderOptions, frame.srcAspect);
    return { outW: frame.outW, outH: frame.outH };
  }

  /**
   * Render a single output sub-tile `(tileX, tileY, tileW, tileH)` (Canvas2D top-left pixels)
   * of a `(fullOutW, fullOutH)` target using the FBO4 result prepared by `preparePassesForExport`.
   */
  public renderPass5Tile(
    fullOutW: number,
    fullOutH: number,
    tileX: number,
    tileY: number,
    tileW: number,
    tileH: number
  ): void {
    if (this.disposed || this.isContextLost() || !this.fbo4) return;
    if (this.canvas.width !== tileW || this.canvas.height !== tileH) {
      this.canvas.width = tileW;
      this.canvas.height = tileH;
    }
    const frame = this.computeOutputFrame(this.recipe, this.renderOptions);
    this.drawPass5(this.recipe, frame, fullOutW, fullOutH, tileX, tileY, tileW, tileH);
  }

  private computeOutputFrame(r: EditRecipe, opts: RenderOptions) {
    const crop: CropRect =
      !opts.ignoreCrop && r.geometry.crop
        ? {
            x: Math.max(0, Math.min(0.95, r.geometry.crop.x)),
            y: Math.max(0, Math.min(0.95, r.geometry.crop.y)),
            w: Math.max(0.05, Math.min(1, r.geometry.crop.w)),
            h: Math.max(0.05, Math.min(1, r.geometry.crop.h)),
          }
        : { x: 0, y: 0, w: 1, h: 1 };

    // Quarter turns swap the display frame dimensions; crop/straighten/flip live in that frame.
    const quarterTurns = (((Math.round(r.geometry.quarterTurns ?? 0)) % 4) + 4) % 4;
    const frameW = quarterTurns % 2 === 1 ? this.workHeight : this.workWidth;
    const frameH = quarterTurns % 2 === 1 ? this.workWidth : this.workHeight;
    const outW = Math.max(1, Math.round(frameW * crop.w));
    const outH = Math.max(1, Math.round(frameH * crop.h));
    const srcAspect = this.workWidth / Math.max(1, this.workHeight);
    const frameAspect = frameW / Math.max(1, frameH);
    const outAspect = outW / Math.max(1, outH);
    const rotRad = ((r.geometry.rotation || 0) * Math.PI) / 180;
    return { crop, quarterTurns, frameW, frameH, outW, outH, srcAspect, frameAspect, outAspect, rotRad };
  }

  private runIntermediatePasses(r: EditRecipe, opts: RenderOptions, srcAspect: number): void {
    // PASS 1: AI Deltas + Multi-Face Overrides + Pure-GPU Skin & Tone -> fbo1
    this.runPass1(r, opts);
    // PASS 2: Procedural Makeup + Eyes/Teeth + Hair Gloss -> fbo2
    this.runPass2(r);
    // PASS 3: Static BG / Bokeh + 60fps Anti-Distortion Liquify Mesh -> fbo3
    this.runPass3(r, srcAspect);
    // PASS 4: Relight + Full Color Grading + Curves + HSL + 3D LUTs + Local Masks -> fbo4
    this.runPass4(r, opts);
  }

  private drawPass5(
    r: EditRecipe,
    frame: ReturnType<CeiviEngine['computeOutputFrame']>,
    fullOutW: number,
    fullOutH: number,
    tileX: number,
    tileY: number,
    tileW: number,
    tileH: number
  ): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, tileW, tileH);
    gl.disable(gl.BLEND);

    const p5 = this.progPass5;
    this.useProgram(p5);
    this.bindTex(0, this.fbo4!.tex, p5, 'uInputTex');
    this.set2f(p5, 'uTexelSize', 1 / this.workWidth, 1 / this.workHeight);
    this.set1f(p5, 'uSrcAspect', frame.frameAspect);
    this.set1f(p5, 'uOutAspect', fullOutW / Math.max(1, fullOutH));
    this.set4f(p5, 'uCropRect', frame.crop.x, frame.crop.y, frame.crop.w, frame.crop.h);
    this.set1f(p5, 'uRotationRad', frame.rotRad);
    this.set2f(p5, 'uFlip', r.geometry.flipH ? 1 : 0, r.geometry.flipV ? 1 : 0);
    this.set1i(p5, 'uQuarterTurns', frame.quarterTurns);
    this.set1f(p5, 'uDistortion', (r.geometry.distortion || 0) / 100);
    this.set4f(
      p5,
      'uTileRect',
      tileX / Math.max(1, fullOutW),
      tileY / Math.max(1, fullOutH),
      tileW / Math.max(1, fullOutW),
      tileH / Math.max(1, fullOutH)
    );
    this.set2f(p5, 'uTilePixelOffset', tileX, fullOutH - tileY - tileH);
    this.set1f(p5, 'uSharpen', (r.color.sharpen || 0) / 100);
    this.set1f(
      p5,
      'uSharpenRadius',
      Math.max(1.0, Math.min(2.6, Math.max(this.workWidth, this.workHeight) / 1400))
    );
    this.set1f(p5, 'uGrain', (r.color.grain || 0) / 100);
    this.set1f(p5, 'uVignette', (r.color.vignette || 0) / 100);
    this.drawFullscreenQuad();
  }

  /**
   * Release all GPU textures, FBOs, buffers, VAOs, and shader programs cleanly.
   * Pass `releaseContext = true` for transient offscreen export engines so the browser
   * immediately frees the WebGL2 context slot during batch exports.
   */
  public dispose(releaseContext: boolean = false): void {
    if (this.disposed) return;
    this.disposed = true;

    this.canvas.removeEventListener('webglcontextlost', this.handleContextLost, false);
    this.canvas.removeEventListener('webglcontextrestored', this.handleContextRestored, false);

    if (this.rafId !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    if (this.isContextLost()) {
      this.textureCache.clear();
      this.lutStripRgbaCache.clear();
      this.loadingPromises.clear();
      this.composedLutTex = null;
      this.composedLutSig = '';
      return;
    }

    const gl = this.gl;
    this.destroyFbos();

    const singleTexs: Array<WebGLTexture | null> = [
      this.baseTex,
      this.originalTex,
      this.blackTex,
      this.neutralGrayTex,
      this.identityLutTex,
      this.composedLutTex,
      this.curveTex,
      this.makeupColorTex,
      this.makeupLightTex,
      this.maskPackATex,
      this.maskPackBTex,
      this.maskPackCTex,
      this.brushMasksTex,
      this.warpMaskUvTex,
    ];
    for (const tex of singleTexs) {
      if (tex) gl.deleteTexture(tex);
    }
    this.baseTex = null;
    this.originalTex = null;
    this.originalTexUrl = null;
    this.composedLutTex = null;
    this.composedLutSig = '';

    for (const entry of this.textureCache.values()) {
      gl.deleteTexture(entry.tex);
    }
    this.textureCache.clear();
    this.lutStripRgbaCache.clear();
    this.loadingPromises.clear();

    gl.deleteBuffer(this.quadVbo);
    gl.deleteVertexArray(this.quadVao);
    gl.deleteBuffer(this.liquifyPosVbo);
    gl.deleteBuffer(this.liquifyUvVbo);
    gl.deleteBuffer(this.liquifyEbo);
    gl.deleteVertexArray(this.liquifyVao);

    const progs = [
      this.progPass1,
      this.progPass2,
      this.progPass3Bg,
      this.progPass3Fg,
      this.progPass4,
      this.progPass5,
      this.progBypass,
    ];
    for (const p of progs) {
      gl.deleteProgram(p.program);
    }

    if (releaseContext) {
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  }

  // ==========================================================================
  // Internal Pass Execution
  // ==========================================================================

  private runPass1(r: EditRecipe, opts?: RenderOptions): void {
    const gl = this.gl;
    const fbo = this.fbo1!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
    gl.viewport(0, 0, fbo.width, fbo.height);
    gl.disable(gl.BLEND);

    const p1 = this.progPass1;
    this.useProgram(p1);

    const assets = this.aiAssets;
    const activeBase = opts?.useOriginalBase && this.originalTex ? this.originalTex : this.baseTex!;
    const eraseTex = this.getCachedTexture(r.manual.eraseMaskDataUrl);
    const ngTex = this.getCachedTexture(assets?.neutralGrayDelta);
    const blemishTex = this.getCachedTexture(assets?.blemishDelta);
    const wrinkleTex = this.getCachedTexture(assets?.wrinkleDelta);
    const clothTex = this.getCachedTexture(assets?.clothDelta);
    const pureBgTex = this.getCachedTexture(assets?.pureBgDelta);
    const enhanceTex = this.getCachedTexture(assets?.enhanceDelta);
    const inpaintTex = this.getCachedTexture(r.manual.inpaintResultUrl);
    const inpaintMaskTex = this.getCachedTexture(r.manual.inpaintMaskDataUrl);

    this.bindTex(0, activeBase, p1, 'uBaseTex');
    this.bindTex(1, this.maskPackATex, p1, 'uMaskA');
    this.bindTex(2, this.maskPackBTex, p1, 'uMaskB');
    this.bindTex(3, this.maskPackCTex, p1, 'uMaskC');
    this.bindTex(4, eraseTex?.tex ?? this.blackTex, p1, 'uEraseMask');
    this.bindTex(5, ngTex?.tex ?? this.neutralGrayTex, p1, 'uNeutralGrayDelta');
    this.bindTex(6, blemishTex?.tex ?? activeBase, p1, 'uBlemishDelta');
    this.bindTex(7, wrinkleTex?.tex ?? activeBase, p1, 'uWrinkleDelta');
    this.bindTex(8, clothTex?.tex ?? activeBase, p1, 'uClothDelta');
    this.bindTex(9, pureBgTex?.tex ?? activeBase, p1, 'uPureBgDelta');
    this.bindTex(10, enhanceTex?.tex ?? activeBase, p1, 'uEnhanceDelta');
    this.bindTex(11, inpaintTex?.tex ?? activeBase, p1, 'uInpaintTex');
    this.bindTex(12, inpaintMaskTex?.tex ?? this.blackTex, p1, 'uInpaintMask');

    const workLong = Math.max(fbo.width, fbo.height);
    const calcLod = (t: { width: number; height: number } | null | undefined): number => {
      if (!t || t.width <= 0 || t.height <= 0) return 0;
      const ratio = workLong / Math.max(t.width, t.height);
      return ratio > 1.02 ? Math.log2(ratio) : 0;
    };

    this.set2f(p1, 'uTexelSize', 1 / fbo.width, 1 / fbo.height);
    this.set4f(
      p1,
      'uDeltaLod',
      calcLod(blemishTex),
      calcLod(wrinkleTex),
      calcLod(clothTex),
      calcLod(pureBgTex)
    );
    this.set1f(p1, 'uHasMasks', this.hasPackedMasks ? 1 : 0);
    this.set1f(p1, 'uHasWrinkleMasks', this.hasWrinkleMasks ? 1 : 0);
    this.set1f(p1, 'uHasEraseMask', eraseTex ? 1 : 0);
    this.set1f(p1, 'uHasNeutralGrayDelta', ngTex ? 1 : 0);
    this.set1f(p1, 'uHasBlemishDelta', blemishTex ? 1 : 0);
    this.set1f(p1, 'uHasWrinkleDelta', wrinkleTex ? 1 : 0);
    this.set1f(p1, 'uHasClothDelta', clothTex ? 1 : 0);
    this.set1f(p1, 'uHasPureBgDelta', pureBgTex ? 1 : 0);
    this.set1f(p1, 'uHasEnhanceDelta', enhanceTex ? 1 : 0);
    this.set1f(p1, 'uHasInpaint', inpaintTex ? 1 : 0);
    this.set1f(p1, 'uHasInpaintMask', inpaintMaskTex ? 1 : 0);

    const g = r.portrait.global;
    this.set4f(
      p1,
      'uGlobalBlemA',
      g.blemish.acne / 100,
      g.blemish.oilShine / 100,
      g.blemish.darkCircles / 100,
      g.blemish.nasolabial / 100
    );
    this.set4f(
      p1,
      'uGlobalBlemB',
      g.blemish.foreheadLines / 100,
      g.blemish.crowsFeet / 100,
      g.blemish.neckLines / 100,
      g.skin.neutralGray / 100
    );
    this.set4f(
      p1,
      'uGlobalSkinA',
      g.skin.smooth / 100,
      g.skin.skin3D / 100,
      g.skin.texturePreserve / 100,
      g.skin.toneUnify / 100
    );
    this.set4f(
      p1,
      'uGlobalSkinB',
      g.skin.whiten / 100,
      g.skin.clarity / 100,
      g.skin.rosy / 100,
      g.skin.warmth / 100
    );

    // Per-face overrides (up to 4 faces)
    const faces = assets?.faces ?? [];
    const overrideEntries = faces.filter((f) => Boolean(r.portrait.faceOverrides[f.id])).slice(0, 4);
    const numOv = overrideEntries.length;
    this.set1i(p1, 'uNumFaceOverrides', numOv);

    if (numOv > 0) {
      const rects = new Float32Array(16);
      const bA = new Float32Array(16);
      const bB = new Float32Array(16);
      const sA = new Float32Array(16);
      const sB = new Float32Array(16);

      for (let i = 0; i < numOv; i++) {
        const face = overrideEntries[i];
        const res = resolvePortraitForFace(r.portrait, face.id);
        const [bx, by, bw, bh] = face.bbox;
        const o = i * 4;
        rects[o] = bx + bw * 0.5;
        rects[o + 1] = by + bh * 0.52;
        rects[o + 2] = Math.max(0.04, bw * 0.68);
        rects[o + 3] = Math.max(0.05, bh * 0.72);

        bA[o] = res.blemish.acne / 100;
        bA[o + 1] = res.blemish.oilShine / 100;
        bA[o + 2] = res.blemish.darkCircles / 100;
        bA[o + 3] = res.blemish.nasolabial / 100;

        bB[o] = res.blemish.foreheadLines / 100;
        bB[o + 1] = res.blemish.crowsFeet / 100;
        bB[o + 2] = res.blemish.neckLines / 100;
        bB[o + 3] = res.skin.neutralGray / 100;

        sA[o] = res.skin.smooth / 100;
        sA[o + 1] = res.skin.skin3D / 100;
        sA[o + 2] = res.skin.texturePreserve / 100;
        sA[o + 3] = res.skin.toneUnify / 100;

        sB[o] = res.skin.whiten / 100;
        sB[o + 1] = res.skin.clarity / 100;
        sB[o + 2] = res.skin.rosy / 100;
        sB[o + 3] = res.skin.warmth / 100;
      }

      this.set4fv(p1, 'uFaceRect', rects);
      this.set4fv(p1, 'uFaceBlemA', bA);
      this.set4fv(p1, 'uFaceBlemB', bB);
      this.set4fv(p1, 'uFaceSkinA', sA);
      this.set4fv(p1, 'uFaceSkinB', sB);
    }

    const aiDenoise = Math.max(r.color.aiDenoise || 0, r.bodyBg.enhance.denoise || 0) / 100;
    this.set4f(
      p1,
      'uSceneParams',
      (r.bodyBg.clothing.dewrinkle || 0) / 100,
      (r.bodyBg.clothing.textureProtect ?? 60) / 100,
      (r.bodyBg.background.pureBgClean || 0) / 100,
      aiDenoise
    );
    this.set1f(p1, 'uEnhanceDetail', (r.bodyBg.enhance.detail || 0) / 100);

    this.drawFullscreenQuad();
  }

  private runPass2(r: EditRecipe): void {
    const gl = this.gl;
    const fbo = this.fbo2!;
    const faces = this.aiAssets?.faces ?? [];

    // Re-rasterize procedural makeup canvases only when faces or makeup/eye/teeth/hairlife params change
    const sig = computeMakeupSignature(r.portrait, faces, fbo.width, fbo.height);
    if (sig !== this.makeupSignature) {
      this.makeupSignature = sig;
      this.makeupBuffers = renderMakeupLayers(
        r.portrait,
        faces,
        fbo.width,
        fbo.height,
        this.makeupBuffers
      );
      this.hasMakeupContent = this.makeupBuffers.hasContent;
      if (this.hasMakeupContent) {
        this.updateTextureFromCanvas(this.makeupColorTex, this.makeupBuffers.colorCanvas);
        this.updateTextureFromCanvas(this.makeupLightTex, this.makeupBuffers.lightCanvas);
      }
    }

    // Determine effective hair gloss (max across global + overrides)
    let hairGloss = r.portrait.global.hair.glossySmooth / 100;
    let globalEyeBright = r.portrait.global.eyesTeeth.eyeBright / 100;
    let globalTeeth =
      Math.max(r.portrait.global.eyesTeeth.teethWhiten, r.portrait.global.eyesTeeth.teethClean * 0.85) / 100;
    for (const face of faces) {
      const res = resolvePortraitForFace(r.portrait, face.id);
      hairGloss = Math.max(hairGloss, res.hair.glossySmooth / 100);
      globalEyeBright = Math.max(globalEyeBright, res.eyesTeeth.eyeBright / 100);
      globalTeeth = Math.max(
        globalTeeth,
        Math.max(res.eyesTeeth.teethWhiten, res.eyesTeeth.teethClean * 0.85) / 100
      );
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
    gl.viewport(0, 0, fbo.width, fbo.height);
    gl.disable(gl.BLEND);

    const p2 = this.progPass2;
    this.useProgram(p2);

    const teethTex = this.getCachedTexture(this.teethMaskUrl);
    const eraseTex = this.getCachedTexture(r.manual.eraseMaskDataUrl);

    this.bindTex(0, this.fbo1!.tex, p2, 'uInputTex');
    this.bindTex(1, this.makeupColorTex, p2, 'uMakeupColorTex');
    this.bindTex(2, this.makeupLightTex, p2, 'uMakeupLightTex');
    this.bindTex(3, this.maskPackATex, p2, 'uMaskA');
    this.bindTex(4, this.maskPackBTex, p2, 'uMaskB');
    this.bindTex(5, teethTex?.tex ?? this.blackTex, p2, 'uTeethMask');
    this.bindTex(6, eraseTex?.tex ?? this.blackTex, p2, 'uEraseMask');

    this.set1f(p2, 'uHasMakeup', this.hasMakeupContent ? 1 : 0);
    this.set1f(p2, 'uHasMasks', this.hasPackedMasks ? 1 : 0);
    this.set1f(p2, 'uHasTeethMask', teethTex ? 1 : 0);
    this.set1f(p2, 'uHasEraseMask', eraseTex ? 1 : 0);
    this.set1f(p2, 'uHairGloss', hairGloss);
    this.set1f(p2, 'uGlobalEyeBright', globalEyeBright);
    this.set1f(p2, 'uGlobalTeeth', globalTeeth);

    this.drawFullscreenQuad();
  }

  private runPass3(r: EditRecipe, srcAspect: number): void {
    const gl = this.gl;
    const fbo3 = this.fbo3!;
    const fboBg = this.fboBg!;
    const assets = this.aiAssets;
    const faces = assets?.faces ?? [];
    const pose = assets?.pose ?? null;
    const poses = assets?.poses;
    const bg = r.bodyBg.background;

    const bodyOrManualLiquify = hasActiveBodyOrManualLiquify(r, pose);
    const cleanBgTex = this.getCachedTexture(assets?.cleanBgPlate);
    const decontamTex = this.getCachedTexture(assets?.decontaminatedFgUrl);
    const bgImageUrl = this.resolveBackgroundImageUrl(r);
    const bgImageTex = this.getCachedTexture(bgImageUrl);

    const isBgReplace = bg.mode === 'solid' || (bg.mode !== 'original' && Boolean(bgImageTex));
    const isBokeh = (bg.bokehBlur || 0) > 0.5;
    const isAntiDistortionProtect =
      Boolean(r.bodyBg.body.bgProtect) && bodyOrManualLiquify && this.hasPersonMask && Boolean(cleanBgTex);

    const useSeparatedBgFg = isBgReplace || isBokeh || isAntiDistortionProtect;

    // Update 64x64 liquify mesh vertices (includes FaceSculpt-Pro & BodySculpt-Pro neural flows!)
    const meshWarped = updateLiquifyMeshPositions(
      this.liquifyMesh,
      r,
      faces,
      pose,
      srcAspect,
      !useSeparatedBgFg,
      poses,
      assets?.sculptFlow
    );
    this.hasActiveWarpMaskUv = meshWarped;
    if (meshWarped) {
      fillInverseMaskUvBuffer(this.liquifyMesh, this.warpMaskUvBuf, 0.15);
      const side = this.liquifyMesh.gridSize + 1;
      this.uploadRgbaBytes(this.warpMaskUvTex, side, side, this.warpMaskUvBuf);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.liquifyPosVbo);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.liquifyMesh.positions);

    if (useSeparatedBgFg) {
      // Sub-pass 3A: Render completely STATIC (zero-distortion) background into fboBg
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboBg.fbo);
      gl.viewport(0, 0, fboBg.width, fboBg.height);
      gl.disable(gl.BLEND);

      const pBg = this.progPass3Bg;
      this.useProgram(pBg);
      this.bindTex(0, this.fbo2!.tex, pBg, 'uPass2Tex');
      this.bindTex(1, cleanBgTex?.tex ?? this.fbo2!.tex, pBg, 'uCleanBgPlate');
      this.bindTex(2, bgImageTex?.tex ?? this.blackTex, pBg, 'uBgImageTex');
      this.bindTex(3, this.maskPackATex, pBg, 'uMaskA');

      const bgModeCode = bg.mode === 'solid' ? 1 : bg.mode !== 'original' && bgImageTex ? 2 : 0;
      const [sr, sg, sb] = parseHexColor01(bg.solidColor);
      this.set1i(pBg, 'uBgMode', bgModeCode);
      this.set3f(pBg, 'uSolidColor', sr, sg, sb);
      this.set1f(pBg, 'uHasCleanBg', cleanBgTex ? 1 : 0);
      this.set1f(pBg, 'uHasBgImage', bgImageTex ? 1 : 0);
      this.set1f(pBg, 'uHasPersonMask', this.hasPersonMask ? 1 : 0);
      this.set1f(pBg, 'uCanvasAspect', srcAspect);
      this.set1f(
        pBg,
        'uBgAspect',
        bgImageTex ? bgImageTex.width / Math.max(1, bgImageTex.height) : srcAspect
      );
      this.set2f(pBg, 'uTexelSize', 1 / fboBg.width, 1 / fboBg.height);
      this.set1f(pBg, 'uBokehBlur', (bg.bokehBlur || 0) / 100);
      this.set1i(pBg, 'uBokehStyle', bg.bokehStyle === 'soft' ? 1 : 0);
      this.drawFullscreenQuad();

      // Sub-pass 3B Step 1: Copy static fboBg cleanly into fbo3 (background stays 100% straight!)
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fboBg.fbo);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, fbo3.fbo);
      gl.blitFramebuffer(
        0,
        0,
        fboBg.width,
        fboBg.height,
        0,
        0,
        fbo3.width,
        fbo3.height,
        gl.COLOR_BUFFER_BIT,
        gl.NEAREST
      );
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo3.fbo);
      gl.viewport(0, 0, fbo3.width, fbo3.height);

      // Sub-pass 3B Step 2: Alpha-composite ONLY the liquified foreground mesh on top of static fboBg!
      const pFg = this.progPass3Fg;
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this.useProgram(pFg);
      this.bindTex(0, this.fbo2!.tex, pFg, 'uPass2Tex');
      this.bindTex(1, this.maskPackATex, pFg, 'uMaskA');
      this.bindTex(2, decontamTex?.tex ?? this.fbo2!.tex, pFg, 'uDecontaminatedFg');
      this.bindTex(3, fboBg.tex, pFg, 'uStaticBgTex');
      this.set1f(pFg, 'uCompositeFgOnly', 1);
      this.set1f(pFg, 'uHasPersonMask', this.hasPersonMask ? 1 : 0);
      this.set1f(pFg, 'uHasDecontamFg', decontamTex ? 1 : 0);
      // Keep raw portrait hair alpha completely untouched during anti-distortion body liquify
      this.set1f(pFg, 'uEdgeFeather', isBgReplace || isBokeh ? (bg.edgeFeather ?? 15) / 100 : 0);
      this.set1f(pFg, 'uDecontaminate', isBgReplace ? (bg.decontaminate ?? 45) / 100 : 0);
      this.set1f(pFg, 'uBgColorMatch', isBgReplace ? (bg.colorMatch ?? 20) / 100 : 0);
      this.set2f(pFg, 'uTexelSize', 1 / fbo3.width, 1 / fbo3.height);
      this.drawLiquifyMesh();
      gl.disable(gl.BLEND);
    } else {
      // Standard single-mesh liquify pass directly into fbo3
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo3.fbo);
      gl.viewport(0, 0, fbo3.width, fbo3.height);
      gl.disable(gl.BLEND);

      const pFg = this.progPass3Fg;
      this.useProgram(pFg);
      this.bindTex(0, this.fbo2!.tex, pFg, 'uPass2Tex');
      this.bindTex(1, this.maskPackATex, pFg, 'uMaskA');
      this.bindTex(2, this.fbo2!.tex, pFg, 'uDecontaminatedFg');
      this.bindTex(3, this.fbo2!.tex, pFg, 'uStaticBgTex');
      this.set1f(pFg, 'uCompositeFgOnly', 0);
      this.set1f(pFg, 'uHasPersonMask', 0);
      this.set1f(pFg, 'uHasDecontamFg', 0);
      this.set1f(pFg, 'uEdgeFeather', 0);
      this.set1f(pFg, 'uDecontaminate', 0);
      this.set1f(pFg, 'uBgColorMatch', 0);
      this.set2f(pFg, 'uTexelSize', 1 / fbo3.width, 1 / fbo3.height);
      this.drawLiquifyMesh();
    }
  }

  private runPass4(r: EditRecipe, opts: RenderOptions): void {
    const gl = this.gl;
    const fbo4 = this.fbo4!;
    const c = r.color;

    // Update 256x1 4-channel monotone cubic spline texture when curve changes
    this.syncCurveTexture(c.curve);

    // Resolve Style 3D LUT, Stage 1b AI 3D LUT (Option A composition), & AI Color Match 3D LUT
    const resolvedStyleLutUrl =
      c.lutDataUrl || (c.lutId ? getLutStripForStyle(c.lutId) : null);
    const styleLutTex = this.getCachedTexture(resolvedStyleLutUrl);
    const aiLutUrl = c.aiLutDataUrl || null;
    const aiLutTex = this.getCachedTexture(aiLutUrl);
    const matchLutTex = this.getCachedTexture(c.colorMatch.lutDataUrl);

    const styleAlpha = styleLutTex ? Math.max(0, Math.min(1, (c.lutIntensity ?? 80) / 100)) : 0;
    const aiAlpha = aiLutTex ? Math.max(0, Math.min(1, (c.aiLutIntensity ?? 100) / 100)) : 0;

    let boundStyleLutTex: WebGLTexture = this.identityLutTex;
    let hasStyleLut = false;
    let boundStyleLutIntensity = 0;
    // 0 = single 1089x33, 1 = dual FG/BG 1089x66, 2 = 3-zone [skin, cloth, bg] 1089x99
    let boundStyleLutMode = 0;
    const lutModeForHeight = (h: number): number =>
      h === LUT_STRIP_HEIGHT * 3 ? 2 : h === LUT_STRIP_HEIGHT * 2 ? 1 : 0;
    const aiLutMode = aiLutTex ? lutModeForHeight(aiLutTex.height) : 0;

    if (styleLutTex && styleAlpha > 1e-4 && aiLutTex && aiAlpha > 1e-4) {
      const aiRgba = aiLutUrl ? this.lutStripRgbaCache.get(aiLutUrl) : undefined;
      const styleRgba = resolvedStyleLutUrl ? this.lutStripRgbaCache.get(resolvedStyleLutUrl) : undefined;
      if (aiRgba && styleRgba && this.composedLutTex) {
        const triReady =
          aiLutMode === 2 && aiRgba.length === LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 3 * 4;
        const dualReady =
          !triReady &&
          aiLutMode === 1 &&
          aiRgba.length === LUT_STRIP_WIDTH * LUT_STRIP_HEIGHT * 2 * 4;
        const zoneTag = triReady ? 3 : dualReady ? 2 : 1;
        const compSig = `${aiLutUrl}|${zoneTag}|${Math.round(aiAlpha * 1000)}|${resolvedStyleLutUrl}|${Math.round(styleAlpha * 1000)}`;
        if (compSig !== this.composedLutSig) {
          if (triReady) {
            const composed = composeTriLutStripsRgba(aiRgba, aiAlpha, styleRgba, styleAlpha);
            this.uploadRgbaBytes(this.composedLutTex, LUT_STRIP_WIDTH, LUT_STRIP_HEIGHT * 3, composed);
          } else if (dualReady) {
            const composed = composeDualLutStripsRgba(aiRgba, aiAlpha, styleRgba, styleAlpha);
            this.uploadRgbaBytes(this.composedLutTex, LUT_STRIP_WIDTH, LUT_STRIP_HEIGHT * 2, composed);
          } else {
            const composed = composeLutStripsRgba(aiRgba, aiAlpha, styleRgba, styleAlpha);
            this.uploadRgbaBytes(this.composedLutTex, LUT_STRIP_WIDTH, LUT_STRIP_HEIGHT, composed);
          }
          this.composedLutSig = compSig;
        }
        boundStyleLutTex = this.composedLutTex;
        hasStyleLut = true;
        boundStyleLutIntensity = 1.0;
        boundStyleLutMode = triReady ? 2 : dualReady ? 1 : 0;
      } else {
        boundStyleLutTex = styleLutTex.tex;
        hasStyleLut = true;
        boundStyleLutIntensity = styleAlpha;
        boundStyleLutMode = lutModeForHeight(styleLutTex.height);
      }
    } else if (styleLutTex && styleAlpha > 1e-4) {
      boundStyleLutTex = styleLutTex.tex;
      hasStyleLut = true;
      boundStyleLutIntensity = styleAlpha;
      boundStyleLutMode = lutModeForHeight(styleLutTex.height);
    } else if (aiLutTex && aiAlpha > 1e-4) {
      boundStyleLutTex = aiLutTex.tex;
      hasStyleLut = true;
      boundStyleLutIntensity = aiAlpha;
      boundStyleLutMode = aiLutMode;
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo4.fbo);
    gl.viewport(0, 0, fbo4.width, fbo4.height);
    gl.disable(gl.BLEND);

    const p4 = this.progPass4;
    this.useProgram(p4);

    this.bindTex(0, this.fbo3!.tex, p4, 'uInputTex');
    this.bindTex(1, this.curveTex, p4, 'uCurveTex');
    this.bindTex(2, boundStyleLutTex, p4, 'uStyleLutTex');
    this.bindTex(3, matchLutTex?.tex ?? this.identityLutTex, p4, 'uMatchLutTex');
    this.bindTex(4, this.maskPackATex, p4, 'uMaskA');
    this.bindTex(5, this.maskPackBTex, p4, 'uMaskB');
    this.bindTex(6, this.brushMasksTex, p4, 'uBrushMasksTex');
    this.bindTex(7, this.warpMaskUvTex, p4, 'uWarpMaskUvTex');

    this.set2f(p4, 'uTexelSize', 1 / fbo4.width, 1 / fbo4.height);
    this.set1f(p4, 'uHasMasks', this.hasPackedMasks ? 1 : 0);
    this.set1f(p4, 'uHasWarpMaskUv', this.hasActiveWarpMaskUv ? 1 : 0);
    this.set1f(p4, 'uWarpMaskMaxShift', 0.15);

    // AI 2.5D Studio Relight
    this.set3f(
      p4,
      'uRelight',
      (r.bodyBg.relight.intensity || 0) / 100,
      ((r.bodyBg.relight.angle || 0) * Math.PI) / 180,
      (r.bodyBg.relight.warmth || 0) / 100
    );

    // Basic Tone & WB
    this.set4f(p4, 'uToneA', c.temp / 100, c.tint / 100, c.exposure, c.brightness / 100);
    this.set4f(p4, 'uToneB', c.contrast / 100, c.highlights / 100, c.shadows / 100, c.whites / 100);
    this.set4f(p4, 'uToneC', c.blacks / 100, c.clarity / 100, c.dehaze / 100, c.vibrance / 100);
    this.set2f(p4, 'uToneD', c.saturation / 100, c.bw ? 1 : 0);

    // Tone curve
    this.set1f(p4, 'uHasCurve', this.curveIsActive ? 1 : 0);

    // 8-Color HSL
    const hslFlat = new Float32Array(24);
    let anyHsl = false;
    for (let i = 0; i < 8; i++) {
      const ch = c.hsl[HSL_COLORS[i]];
      if (ch) {
        hslFlat[i * 3] = ch.h / 100;
        hslFlat[i * 3 + 1] = ch.s / 100;
        hslFlat[i * 3 + 2] = ch.l / 100;
        if (Math.abs(ch.h) > 0.01 || Math.abs(ch.s) > 0.01 || Math.abs(ch.l) > 0.01) {
          anyHsl = true;
        }
      }
    }
    this.set1f(p4, 'uHasHsl', anyHsl ? 1 : 0);
    if (anyHsl) {
      this.set3fv(p4, 'uHsl', hslFlat);
    }

    // 3-Wheel Color Grading
    const cg = c.colorGrading;
    const anyCg =
      cg.shadows.sat > 0.1 ||
      Math.abs(cg.shadows.lum) > 0.1 ||
      cg.midtones.sat > 0.1 ||
      Math.abs(cg.midtones.lum) > 0.1 ||
      cg.highlights.sat > 0.1 ||
      Math.abs(cg.highlights.lum) > 0.1;
    this.set1f(p4, 'uHasColorGrading', anyCg ? 1 : 0);
    if (anyCg) {
      this.set3f(p4, 'uCgShadows', cg.shadows.hue, cg.shadows.sat / 100, cg.shadows.lum / 100);
      this.set3f(p4, 'uCgMidtones', cg.midtones.hue, cg.midtones.sat / 100, cg.midtones.lum / 100);
      this.set3f(p4, 'uCgHighlights', cg.highlights.hue, cg.highlights.sat / 100, cg.highlights.lum / 100);
      this.set1f(p4, 'uCgBalance', cg.balance / 100);
    }

    // Multi-Zone 3D LUTs (uStyleLutTex binds style LUT, AI LUT, or Option A composed L_style o L_ai)
    this.set1f(p4, 'uHasStyleLut', hasStyleLut ? 1 : 0);
    this.set1f(p4, 'uStyleLutIntensity', boundStyleLutIntensity);
    this.set1f(p4, 'uStyleLutDual', boundStyleLutMode);
    this.set1f(p4, 'uHasMatchLut', matchLutTex ? 1 : 0);
    this.set1f(p4, 'uMatchLutIntensity', (c.colorMatch.intensity ?? 100) / 100);
    this.set1f(p4, 'uMatchSkinProtect', (c.colorMatch.skinProtect ?? 70) / 100);

    // Local Masks (up to 8 enabled)
    const enabledMasks = (r.localMasks || []).filter((m) => m.enabled).slice(0, 8);
    const numLocal = enabledMasks.length;
    this.set1i(p4, 'uNumLocalMasks', numLocal);

    let overlayMode = 0;
    let overlayIdx = -1;

    if (numLocal > 0) {
      const types = new Int32Array(8);
      const params = new Float32Array(32);
      const geomA = new Float32Array(32);
      const geomB = new Float32Array(32);
      const adjA = new Float32Array(32);
      const adjB = new Float32Array(32);

      for (let i = 0; i < numLocal; i++) {
        const m: LocalMaskItem = enabledMasks[i];
        types[i] = LOCAL_MASK_TYPE_CODE[m.type] ?? 0;

        const o = i * 4;
        const brushCh = this.brushMaskChannels.get(m.id) ?? 0;
        params[o] = m.inverted ? 1 : 0;
        params[o + 1] = (m.feather ?? 20) / 100;
        params[o + 2] = (m.opacity ?? 100) / 100;
        params[o + 3] = brushCh;

        if (m.type === 'linear') {
          geomA[o] = m.geometry?.x1 ?? 0.5;
          geomA[o + 1] = m.geometry?.y1 ?? 0.15;
          geomA[o + 2] = m.geometry?.x2 ?? 0.5;
          geomA[o + 3] = m.geometry?.y2 ?? 0.85;
        } else if (m.type === 'radial') {
          geomA[o] = m.geometry?.cx ?? 0.5;
          geomA[o + 1] = m.geometry?.cy ?? 0.45;
          geomA[o + 2] = m.geometry?.rx ?? 0.28;
          geomA[o + 3] = m.geometry?.ry ?? 0.32;
          geomB[o] = ((m.geometry?.rotation ?? 0) * Math.PI) / 180;
        }

        adjA[o] = m.adjustments.exposure;
        adjA[o + 1] = m.adjustments.temp / 100;
        adjA[o + 2] = m.adjustments.tint / 100;
        adjA[o + 3] = m.adjustments.contrast / 100;

        adjB[o] = m.adjustments.saturation / 100;
        adjB[o + 1] = m.adjustments.clarity / 100;
        adjB[o + 2] = m.adjustments.highlights / 100;
        adjB[o + 3] = m.adjustments.shadows / 100;

        if (opts.showMaskOverlay && opts.activeMaskId && m.id === opts.activeMaskId) {
          overlayMode = 1;
          overlayIdx = i;
        }
      }

      this.set1iv(p4, 'uLocalType', types);
      this.set4fv(p4, 'uLocalParams', params);
      this.set4fv(p4, 'uLocalGeomA', geomA);
      this.set4fv(p4, 'uLocalGeomB', geomB);
      this.set4fv(p4, 'uLocalAdjA', adjA);
      this.set4fv(p4, 'uLocalAdjB', adjB);
    }

    if (opts.showMaskOverlay && overlayMode === 0) {
      if (opts.activeMaskId === 'skin') {
        overlayMode = 3;
      } else if (numLocal > 0 && !opts.activeMaskId) {
        overlayMode = 1;
        overlayIdx = numLocal - 1;
      } else {
        overlayMode = 2; // default: highlight AI person mask
      }
    }

    this.set1i(p4, 'uOverlayMode', overlayMode);
    this.set1i(p4, 'uOverlayMaskIndex', overlayIdx);

    this.drawFullscreenQuad();
  }

  // ==========================================================================
  // Asset Preloading & Semantic Mask RGBA Packing
  // ==========================================================================

  private resolveBackgroundImageUrl(r: EditRecipe): string | null {
    const bg = r.bodyBg.background;
    // Preset backgrounds are generated client-side and stored as data URLs in customBgUrl.
    if (bg.mode === 'custom' || bg.mode === 'preset') return bg.customBgUrl || null;
    return null;
  }

  private preloadRecipeTextures(r: EditRecipe): void {
    const styleLutUrl =
      r.color.lutDataUrl || (r.color.lutId ? getLutStripForStyle(r.color.lutId) : null);
    const urls = [
      styleLutUrl,
      r.color.aiLutDataUrl ?? null,
      r.color.colorMatch.lutDataUrl,
      r.manual.inpaintResultUrl,
      r.manual.inpaintMaskDataUrl,
      r.manual.eraseMaskDataUrl,
      this.resolveBackgroundImageUrl(r),
    ].filter((u): u is string => Boolean(u));

    for (const url of urls) {
      if (!this.textureCache.has(url) && !this.loadingPromises.has(url)) {
        const p = this.ensureCachedTexture(url).then((entry) => {
          if (entry && !this.disposed) this.scheduleRender();
        });
        this.trackTask(p);
      }
    }

    // Pack custom brush local masks (up to 4) into brushMasksTex without premature signature commit
    const brushMasks = (r.localMasks || [])
      .filter((m) => m.enabled && m.type === 'brush' && Boolean(m.brushMaskDataUrl))
      .slice(0, 4);
    const brushSig = brushMasks.map((m) => `${m.id}:${m.brushMaskDataUrl}`).join('|');
    if (brushSig !== this.committedBrushSignature && brushSig !== this.inflightBrushSignature) {
      this.brushMaskChannels.clear();
      brushMasks.forEach((m, idx) => this.brushMaskChannels.set(m.id, idx));
      const myBrushGen = ++this.brushPackGen;
      if (brushMasks.length === 0) {
        this.committedBrushSignature = '';
        this.inflightBrushSignature = '';
        this.uploadRgbaBytes(this.brushMasksTex, 1, 1, new Uint8Array([0, 0, 0, 0]));
      } else {
        this.inflightBrushSignature = brushSig;
        const p = this.packBrushMasks(brushMasks, myBrushGen, brushSig).finally(() => {
          if (this.inflightBrushSignature === brushSig) {
            this.inflightBrushSignature = '';
          }
        });
        this.trackTask(p);
      }
    }
  }

  private async packSemanticMasks(
    assets: PhotoAiAssets,
    myMaskGen: number,
    expectedSig: string
  ): Promise<void> {
    const masks = assets.masks || {};
    const personUrl = assets.alphaMatteUrl || masks.person || null;
    const faceSkinUrl = masks.faceSkin || null;
    const skinUrl = masks.skin || masks.bodySkin || null;
    const hairUrl = masks.hair || null;
    const clothesUrl = masks.clothes || null;
    const bgUrl = masks.background || null;
    const eyesUrl = masks.eyes || null;
    const lipsUrl = masks.lips || null;
    const undereyeUrl = masks.undereye || null;
    const nasolabialUrl = masks.nasolabial || null;
    const foreheadUrl = masks.forehead || null;
    const neckUrl = masks.neck || null;

    const loadOpt = async (url: string | null): Promise<HTMLImageElement | null> => {
      if (!url) return null;
      try {
        return await loadHtmlImage(url);
      } catch {
        return null;
      }
    };

    const [
      personImg,
      faceSkinImg,
      skinImg,
      hairImg,
      clothesImg,
      bgImg,
      eyesImg,
      lipsImg,
      undereyeImg,
      nasolabialImg,
      foreheadImg,
      neckImg,
    ] = await Promise.all([
      loadOpt(personUrl),
      loadOpt(faceSkinUrl),
      loadOpt(skinUrl),
      loadOpt(hairUrl),
      loadOpt(clothesUrl),
      loadOpt(bgUrl),
      loadOpt(eyesUrl),
      loadOpt(lipsUrl),
      loadOpt(undereyeUrl),
      loadOpt(nasolabialUrl),
      loadOpt(foreheadUrl),
      loadOpt(neckUrl),
    ]);

    if (this.disposed || myMaskGen !== this.maskPackGen) return;

    const refImg =
      personImg ||
      faceSkinImg ||
      skinImg ||
      hairImg ||
      clothesImg ||
      bgImg ||
      eyesImg ||
      lipsImg ||
      undereyeImg ||
      nasolabialImg ||
      foreheadImg ||
      neckImg;
    if (!refImg) {
      this.hasPackedMasks = false;
      this.hasPersonMask = false;
      this.hasWrinkleMasks = false;
      this.committedMaskPackSignature = '';
      return;
    }

    // Cap packed mask dimensions at 1024px long edge for crisp matting & fast CPU channel packing
    const maxMaskDim = 1024;
    const rw = refImg.naturalWidth || this.workWidth || 512;
    const rh = refImg.naturalHeight || this.workHeight || 512;
    const scale = Math.min(1, maxMaskDim / Math.max(rw, rh));
    const mw = Math.max(16, Math.round(rw * scale));
    const mh = Math.max(16, Math.round(rh * scale));

    const readGray = (img: HTMLImageElement | null): Uint8ClampedArray | null => {
      if (!img) return null;
      return this.extractMaskChannel(img, mw, mh);
    };

    const pack4 = (
      chR: Uint8ClampedArray | null,
      chG: Uint8ClampedArray | null,
      chB: Uint8ClampedArray | null,
      chA: Uint8ClampedArray | null
    ): Uint8Array => {
      const out = new Uint8Array(mw * mh * 4);
      const total = mw * mh;
      for (let i = 0; i < total; i++) {
        const p = i * 4;
        out[p] = chR ? chR[p] : 0;
        out[p + 1] = chG ? chG[p] : 0;
        out[p + 2] = chB ? chB[p] : 0;
        out[p + 3] = chA ? chA[p] : 0;
      }
      return out;
    };

    const gPerson = readGray(personImg);
    const gFaceSkin = readGray(faceSkinImg);
    const gSkin = readGray(skinImg);
    const gHair = readGray(hairImg);
    const packA = pack4(gPerson, gFaceSkin, gSkin, gHair);

    const gClothes = readGray(clothesImg);
    const gBg = readGray(bgImg);
    const gEyes = readGray(eyesImg);
    const gLips = readGray(lipsImg);
    const packB = pack4(gClothes, gBg, gEyes, gLips);

    const gUndereye = readGray(undereyeImg);
    const gNasolabial = readGray(nasolabialImg);
    const gForehead = readGray(foreheadImg);
    const gNeck = readGray(neckImg);
    const packC = pack4(gUndereye, gNasolabial, gForehead, gNeck);

    // Re-check generation right before GPU upload & commit
    if (this.disposed || myMaskGen !== this.maskPackGen) return;

    this.uploadRgbaBytes(this.maskPackATex, mw, mh, packA);
    this.uploadRgbaBytes(this.maskPackBTex, mw, mh, packB);
    this.uploadRgbaBytes(this.maskPackCTex, mw, mh, packC);

    this.committedMaskPackSignature = expectedSig;
    this.hasPackedMasks = true;
    this.hasPersonMask = Boolean(gPerson);
    this.hasWrinkleMasks = Boolean(gUndereye || gNasolabial || gForehead || gNeck);
    this.scheduleRender();
  }

  private async packBrushMasks(
    brushMasks: LocalMaskItem[],
    myBrushGen: number,
    expectedSig: string
  ): Promise<void> {
    const imgs = await Promise.all(
      brushMasks.map(async (m) => {
        if (!m.brushMaskDataUrl) return null;
        try {
          return await loadHtmlImage(m.brushMaskDataUrl);
        } catch {
          return null;
        }
      })
    );
    if (this.disposed || myBrushGen !== this.brushPackGen) return;

    const first = imgs.find(Boolean);
    if (!first) return;

    const mw = Math.min(512, Math.max(64, first.naturalWidth || 512));
    const mh = Math.min(512, Math.max(64, first.naturalHeight || 512));
    const packed = new Uint8Array(mw * mh * 4);

    for (let ch = 0; ch < Math.min(4, imgs.length); ch++) {
      const img = imgs[ch];
      if (!img) continue;
      const rgba = this.extractMaskChannel(img, mw, mh);
      if (!rgba) continue;
      for (let i = 0; i < mw * mh; i++) {
        const p = i * 4;
        // Works for both white-on-black and colored strokes on transparent background
        const maxRgb = Math.max(rgba[p], rgba[p + 1], rgba[p + 2]);
        packed[p + ch] = Math.round((maxRgb * rgba[p + 3]) / 255);
      }
    }

    if (this.disposed || myBrushGen !== this.brushPackGen) return;
    this.uploadRgbaBytes(this.brushMasksTex, mw, mh, packed);
    this.committedBrushSignature = expectedSig;
    this.scheduleRender();
  }

  private extractMaskChannel(
    img: HTMLImageElement,
    w: number,
    h: number
  ): Uint8ClampedArray | null {
    if (typeof document === 'undefined') return null;
    if (!this.maskScratchCanvas) {
      this.maskScratchCanvas = document.createElement('canvas');
      this.maskScratchCtx = this.maskScratchCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }
    if (this.maskScratchCanvas.width !== w || this.maskScratchCanvas.height !== h) {
      this.maskScratchCanvas.width = w;
      this.maskScratchCanvas.height = h;
    }
    const ctx = this.maskScratchCtx;
    if (!ctx) return null;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h).data;
  }

  private syncCurveTexture(curve: ColorSettings['curve']): void {
    const sig = JSON.stringify(curve);
    if (sig === this.curveSignature) return;
    this.curveSignature = sig;
    this.curveIsActive =
      !isIdentityCurve(curve.rgb) ||
      !isIdentityCurve(curve.r) ||
      !isIdentityCurve(curve.g) ||
      !isIdentityCurve(curve.b);
    if (this.curveIsActive) {
      const lutBytes = buildCurveLut256(curve);
      this.uploadRgbaBytes(this.curveTex, 256, 1, lutBytes);
    }
  }

  private getCachedTexture(url: string | null | undefined): CachedTextureEntry | null {
    if (!url) return null;
    return this.textureCache.get(url) ?? null;
  }

  private ensureCachedTexture(url: string): Promise<CachedTextureEntry | null> {
    if (this.isContextLost()) return Promise.resolve(null);
    const existing = this.textureCache.get(url);
    if (existing) return Promise.resolve(existing);
    const inflight = this.loadingPromises.get(url);
    if (inflight) return inflight;

    const promise = loadHtmlImage(url)
      .then((img) => {
        if (this.disposed || this.isContextLost()) return null;
        // Evict oldest entries if cache grows beyond 48 GPU textures to keep VRAM lean
        if (this.textureCache.size >= 48) {
          const oldestKey = this.textureCache.keys().next().value;
          if (oldestKey) {
            const old = this.textureCache.get(oldestKey);
            if (old) this.gl.deleteTexture(old.tex);
            this.textureCache.delete(oldestKey);
            this.lutStripRgbaCache.delete(oldestKey);
          }
        }
        const w = img.naturalWidth || img.width || 1;
        const h = img.naturalHeight || img.height || 1;
        if (
          w === LUT_STRIP_WIDTH &&
          (h === LUT_STRIP_HEIGHT || h === LUT_STRIP_HEIGHT * 2 || h === LUT_STRIP_HEIGHT * 3)
        ) {
          const rgba = this.extractMaskChannel(img, w, h);
          if (rgba) {
            this.lutStripRgbaCache.set(url, new Uint8ClampedArray(rgba));
          }
        }
        const tex = this.uploadImageTexture(img);
        const entry: CachedTextureEntry = {
          tex,
          width: w,
          height: h,
          url,
        };
        this.textureCache.set(url, entry);
        return entry;
      })
      .catch(() => null)
      .finally(() => {
        this.loadingPromises.delete(url);
      });

    this.loadingPromises.set(url, promise);
    return promise;
  }

  private trackTask(p: Promise<unknown>): void {
    const wasEmpty = this.pendingTasks.size === 0;
    this.pendingTasks.add(p);
    if (wasEmpty && !this.disposed) {
      this.onPendingAssetsChange?.(true);
    }
    p.finally(() => {
      this.pendingTasks.delete(p);
      if (this.pendingTasks.size === 0 && !this.disposed) {
        this.onPendingAssetsChange?.(false);
      }
    });
  }

  // ==========================================================================
  // WebGL2 Low-Level Helpers (FBO Negotiation, Shaders, Textures, Uniforms)
  // ==========================================================================

  private detectFloatFboSupport(): {
    supported: boolean;
    internalFormat: number;
    type: number;
  } {
    const gl = this.gl;
    const extHalf = gl.getExtension('EXT_color_buffer_half_float');
    const extFloat = gl.getExtension('EXT_color_buffer_float');

    if (extHalf || extFloat) {
      // Empirically test a 4x4 RGBA16F FBO completeness — critical to prevent SwiftShader black screens!
      const testTex = gl.createTexture();
      const testFbo = gl.createFramebuffer();
      if (testTex && testFbo) {
        gl.bindTexture(gl.TEXTURE_2D, testTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 4, 4, 0, gl.RGBA, gl.HALF_FLOAT, null);

        gl.bindFramebuffer(gl.FRAMEBUFFER, testFbo);
        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          gl.TEXTURE_2D,
          testTex,
          0
        );
        const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.deleteFramebuffer(testFbo);
        gl.deleteTexture(testTex);

        if (status === gl.FRAMEBUFFER_COMPLETE) {
          return {
            supported: true,
            internalFormat: gl.RGBA16F,
            type: gl.HALF_FLOAT,
          };
        }
      }
    }

    // Graceful zero-error fallback to RGBA8
    return {
      supported: false,
      internalFormat: gl.RGBA8,
      type: gl.UNSIGNED_BYTE,
    };
  }

  private createFbo(width: number, height: number): FboTarget {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      this.fboInternalFormat,
      width,
      height,
      0,
      gl.RGBA,
      this.fboType,
      null
    );

    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

    // Extra defensive fallback if RGBA16F fails at full image resolution
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE && this.floatFboSupported) {
      this.floatFboSupported = false;
      this.fboInternalFormat = gl.RGBA8;
      this.fboType = gl.UNSIGNED_BYTE;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex, width, height };
  }

  private ensureFbos(width: number, height: number): void {
    if (this.workWidth === width && this.workHeight === height && this.fbo1) {
      return;
    }
    this.destroyFbos();
    this.workWidth = width;
    this.workHeight = height;
    this.fbo1 = this.createFbo(width, height);
    this.fbo2 = this.createFbo(width, height);
    this.fboBg = this.createFbo(width, height);
    this.fbo3 = this.createFbo(width, height);
    this.fbo4 = this.createFbo(width, height);
  }

  private destroyFbos(): void {
    const gl = this.gl;
    const targets = [this.fbo1, this.fbo2, this.fboBg, this.fbo3, this.fbo4];
    for (const t of targets) {
      if (t) {
        gl.deleteFramebuffer(t.fbo);
        gl.deleteTexture(t.tex);
      }
    }
    this.fbo1 = null;
    this.fbo2 = null;
    this.fboBg = null;
    this.fbo3 = null;
    this.fbo4 = null;
  }

  private createSolidTexture(r: number, g: number, b: number, a: number): WebGLTexture {
    return this.createRgbaTexture(1, 1, new Uint8Array([r, g, b, a]));
  }

  private createRgbaTexture(width: number, height: number, data: Uint8Array): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    this.uploadRgbaBytes(tex, width, height, data);
    return tex;
  }

  private uploadRgbaBytes(tex: WebGLTexture, width: number, height: number, data: Uint8Array): void {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  }

  private uploadImageTexture(source: TexImageSource, generateMipmap = false): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    this.updateTextureFromCanvas(tex, source, generateMipmap);
    return tex;
  }

  private updateTextureFromCanvas(
    tex: WebGLTexture,
    source: TexImageSource,
    generateMipmap = false
  ): void {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    if (
      generateMipmap &&
      typeof gl.generateMipmap === 'function' &&
      typeof gl.LINEAR_MIPMAP_LINEAR === 'number'
    ) {
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    } else {
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    }
  }

  private compileShader(type: number, source: string, label: string): WebGLShader {
    const gl = this.gl;
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader) || 'Unknown shader compile error';
      gl.deleteShader(shader);
      throw new Error(`[CeiviEngine] Shader compile failed (${label}): ${log}`);
    }
    return shader;
  }

  private createProgramBundle(vertSrc: string, fragSrc: string, label: string): ProgramBundle {
    const gl = this.gl;
    const vs = this.compileShader(gl.VERTEX_SHADER, vertSrc, `${label}_VS`);
    const fs = this.compileShader(gl.FRAGMENT_SHADER, fragSrc, `${label}_FS`);
    const program = gl.createProgram()!;
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program) || 'Unknown link error';
      gl.deleteProgram(program);
      throw new Error(`[CeiviEngine] Program link failed (${label}): ${log}`);
    }
    return { program, uniforms: new Map() };
  }

  private getUniform(bundle: ProgramBundle, name: string): WebGLUniformLocation | null {
    if (bundle.uniforms.has(name)) {
      return bundle.uniforms.get(name)!;
    }
    const loc = this.gl.getUniformLocation(bundle.program, name);
    bundle.uniforms.set(name, loc);
    return loc;
  }

  private useProgram(bundle: ProgramBundle): void {
    this.gl.useProgram(bundle.program);
  }

  private bindTex(unit: number, tex: WebGLTexture, bundle: ProgramBundle, uniformName: string): void {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const loc = this.getUniform(bundle, uniformName);
    if (loc !== null) gl.uniform1i(loc, unit);
  }

  private set1i(bundle: ProgramBundle, name: string, v: number): void {
    const loc = this.getUniform(bundle, name);
    if (loc !== null) this.gl.uniform1i(loc, v);
  }

  private set1iv(bundle: ProgramBundle, name: string, v: Int32Array): void {
    const loc = this.getUniform(bundle, name);
    if (loc !== null) this.gl.uniform1iv(loc, v);
  }

  private set1f(bundle: ProgramBundle, name: string, v: number): void {
    const loc = this.getUniform(bundle, name);
    if (loc !== null) this.gl.uniform1f(loc, v);
  }

  private set2f(bundle: ProgramBundle, name: string, x: number, y: number): void {
    const loc = this.getUniform(bundle, name);
    if (loc !== null) this.gl.uniform2f(loc, x, y);
  }

  private set3f(bundle: ProgramBundle, name: string, x: number, y: number, z: number): void {
    const loc = this.getUniform(bundle, name);
    if (loc !== null) this.gl.uniform3f(loc, x, y, z);
  }

  private set3fv(bundle: ProgramBundle, name: string, v: Float32Array): void {
    const loc = this.getUniform(bundle, name);
    if (loc !== null) this.gl.uniform3fv(loc, v);
  }

  private set4f(
    bundle: ProgramBundle,
    name: string,
    x: number,
    y: number,
    z: number,
    w: number
  ): void {
    const loc = this.getUniform(bundle, name);
    if (loc !== null) this.gl.uniform4f(loc, x, y, z, w);
  }

  private set4fv(bundle: ProgramBundle, name: string, v: Float32Array): void {
    const loc = this.getUniform(bundle, name);
    if (loc !== null) this.gl.uniform4fv(loc, v);
  }

  private drawFullscreenQuad(): void {
    const gl = this.gl;
    gl.bindVertexArray(this.quadVao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }

  private drawLiquifyMesh(): void {
    const gl = this.gl;
    gl.bindVertexArray(this.liquifyVao);
    gl.drawElements(gl.TRIANGLES, this.liquifyMesh.indexCount, gl.UNSIGNED_SHORT, 0);
    gl.bindVertexArray(null);
  }
}
