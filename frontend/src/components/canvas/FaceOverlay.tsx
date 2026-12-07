import React from 'react';
import { UserCheck, Users } from 'lucide-react';
import type { DetectedFace, FaceRole } from '../../types/recipe';

export interface FaceOverlayProps {
  faces: DetectedFace[];
  activeFaceId: 'all' | string;
  onSelectFace: (faceId: 'all' | string) => void;
  visible: boolean;
  /** Optional map indicating which faceIds currently have custom overrides */
  overriddenFaceIds?: Set<string>;
}

const ROLE_LABELS: Record<FaceRole, string> = {
  female_adult: '青年女',
  male_adult: '青年男',
  child: '儿童',
  elder_female: '中老年女',
  elder_male: '中老年男',
};

export const FaceOverlay: React.FC<FaceOverlayProps> = ({
  faces,
  activeFaceId,
  onSelectFace,
  visible,
  overriddenFaceIds,
}) => {
  if (!visible || !faces || faces.length === 0) return null;

  return (
    <div
      className="pointer-events-none absolute inset-0 z-20"
      data-testid="face-overlay"
    >
      {faces.map((face, idx) => {
        const [x, y, w, h] = face.bbox;
        const isSelected = activeFaceId === face.id;
        const isAllMode = activeFaceId === 'all';
        const hasOverride = overriddenFaceIds?.has(face.id);
        const roleLabel = ROLE_LABELS[face.role] || face.label || `人物 ${idx + 1}`;

        return (
          <button
            key={face.id}
            type="button"
            data-testid={`face-box-${face.id}`}
            onClick={(e) => {
              e.stopPropagation();
              onSelectFace(isSelected ? 'all' : face.id);
            }}
            style={{
              left: `${x * 100}%`,
              top: `${y * 100}%`,
              width: `${w * 100}%`,
              height: `${h * 100}%`,
            }}
            title={
              isSelected
                ? `当前已选中「${face.label || `人物 ${idx + 1}`}」，再次点击切回全部人物`
                : `点击切换到「${face.label || `人物 ${idx + 1}`}」单人独立调参`
            }
            className={`pointer-events-auto absolute rounded-md transition-all duration-150 cursor-pointer group ${
              isSelected
                ? 'border-2 border-[#F5A623] bg-[#F5A623]/[0.07] shadow-[0_0_0_1px_rgba(0,0,0,0.6),0_0_18px_rgba(245,166,35,0.35)]'
                : isAllMode
                ? 'border border-[#F5A623]/75 bg-transparent hover:border-[#FFB84D] hover:bg-[#F5A623]/[0.08]'
                : 'border border-white/45 bg-transparent hover:border-[#F5A623]/90 hover:bg-[#F5A623]/[0.06]'
            }`}
          >
            {/* Corner ticks for pro facial recognition look */}
            <span className="pointer-events-none absolute -top-[1px] -left-[1px] w-2.5 h-2.5 border-t-2 border-l-2 border-[#F5A623] rounded-tl-[3px]" />
            <span className="pointer-events-none absolute -top-[1px] -right-[1px] w-2.5 h-2.5 border-t-2 border-r-2 border-[#F5A623] rounded-tr-[3px]" />
            <span className="pointer-events-none absolute -bottom-[1px] -left-[1px] w-2.5 h-2.5 border-b-2 border-l-2 border-[#F5A623] rounded-bl-[3px]" />
            <span className="pointer-events-none absolute -bottom-[1px] -right-[1px] w-2.5 h-2.5 border-b-2 border-r-2 border-[#F5A623] rounded-br-[3px]" />

            {/* Floating face tag pill */}
            <span
              className={`absolute -top-6 left-0 inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium whitespace-nowrap shadow-md transition-colors ${
                isSelected
                  ? 'bg-[#F5A623] text-[#111214]'
                  : 'bg-[#14161A]/90 text-[#ECEEF2] border border-white/15 group-hover:border-[#F5A623]/60'
              }`}
            >
              {isSelected ? (
                <UserCheck className="w-2.5 h-2.5" />
              ) : (
                <Users className="w-2.5 h-2.5 text-[#F5A623]" />
              )}
              <span>
                人物 {idx + 1} · {roleLabel}
              </span>
              {hasOverride && (
                <span
                  className={`px-1 rounded text-[9px] ${
                    isSelected ? 'bg-black/20 text-[#111214]' : 'bg-[#F5A623]/25 text-[#FFB84D]'
                  }`}
                >
                  独立
                </span>
              )}
            </span>
          </button>
        );
      })}
    </div>
  );
};

export default FaceOverlay;
