export {
  CeiviEngine,
  CeiviEngine as PixCakeEngine,
  computeWhiteBalanceFromRgb,
  type EngineCapabilities,
  type EngineOptions,
  type RenderOptions,
} from './CeiviEngine';

export {
  exportPhotoBlob,
  exportPhotoWithMetadata,
  buildExportFilename,
  computeSafeExportDimensions,
  triggerBlobDownload,
  MAX_SAFE_CANVAS_PIXELS,
  EXPORT_TILE_MAX_EDGE,
  type ExportPhotoMetadata,
} from './exporter';

export {
  computeHistogram,
  computeHistogramFromRgba,
  createEmptyHistogram,
} from './histogram';

export {
  clamp01,
  normalizeCurvePoints,
  createMonotoneCubicSpline,
  evaluateMonotoneCubicSpline,
  isIdentityCurve,
  buildCurveLut256,
  lut3DIndexToPixel,
  computeLut3DSampleCoords,
  sampleLutStripTrilinear,
  createIdentityLutStripRgba,
} from './curveMath';

export {
  LIQUIFY_GRID_SIZE,
  resolveEffectiveAutoFaceWeights,
  extractFaceAnchors,
  hasActiveLiquify,
  collectWarpOps,
  evaluateWarpOpsAt,
  computeLiquifyDisplacements,
  createBaseLiquifyMesh,
  updateLiquifyMeshPositions,
  buildLiquifyMeshGeometry,
  type Vec2,
  type FaceAnchors,
  type LiquifyMeshGeometry,
} from './liquifyMesh';

export {
  computeMakeupSignature,
  renderMakeupLayers,
  type MakeupLayerBuffers,
} from './makeupLayer';
