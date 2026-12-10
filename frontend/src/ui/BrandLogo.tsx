import React, { useId, useState } from 'react';

export interface BrandLogoProps {
  /** Pixel size (width & height). Defaults to 40. */
  size?: number;
  /**
   * When true, continuously loops the choreographed loading animation:
   * center photo card 3D flips -> twin stars twinkle sequentially.
   */
  loading?: boolean;
  /**
   * When true (and not loading), hovering or clicking plays one crisp
   * flip + twinkle animation cycle.
   */
  interactive?: boolean;
  /**
   * 'badge' renders the full rounded-square dark warm-glow app icon (default).
   * 'mark' omits the outer squircle box for compact inline placements.
   */
  variant?: 'badge' | 'mark';
  className?: string;
  'aria-label'?: string;
}

/**
 * 曦微 · Ceivi Studio unified warm-dawn brand logo with layered SVG motion.
 *
 * Layered into 3 aligned planes so CSS 3D perspective card-flipping and
 * sequential 4-point star twinkling run smoothly across all WebKit/Blink browsers.
 */
export const BrandLogo: React.FC<BrandLogoProps> = ({
  size = 40,
  loading = false,
  interactive = false,
  variant = 'badge',
  className = '',
  'aria-label': ariaLabel = '曦微 Ceivi',
}) => {
  const uid = useId().replace(/:/g, '');
  const [burstKey, setBurstKey] = useState(0);

  const triggerBurst = () => {
    if (!interactive || loading) return;
    setBurstKey((k) => k + 1);
  };

  const stateClass = loading
    ? 'ceivi-logo--loading'
    : burstKey > 0
      ? 'ceivi-logo--burst'
      : '';

  const showBadge = variant === 'badge';

  return (
    <span
      role="img"
      aria-label={ariaLabel}
      data-testid={loading ? 'brand-logo-loading' : 'brand-logo'}
      data-loading={loading ? 'true' : 'false'}
      onMouseEnter={interactive ? triggerBurst : undefined}
      onClick={interactive ? triggerBurst : undefined}
      style={{ width: size, height: size }}
      className={`relative inline-block shrink-0 select-none align-middle ${
        interactive ? 'cursor-pointer' : ''
      } ${stateClass} ${className}`}
    >
      {/* Layer 1: Background squircle, warm ambient aura, and sweeping C-ribbon */}
      <svg
        viewBox="0 0 128 128"
        width={size}
        height={size}
        className="absolute inset-0 w-full h-full overflow-visible"
        aria-hidden="true"
      >
        <defs>
          <radialGradient id={`${uid}-bg`} cx="50%" cy="46%" r="66%">
            <stop offset="0%" stopColor="#211819" />
            <stop offset="68%" stopColor="#121014" />
            <stop offset="100%" stopColor="#2E1C18" />
          </radialGradient>
          <radialGradient id={`${uid}-aura`} cx="50%" cy="54%" r="48%">
            <stop offset="0%" stopColor="#FF8A65" stopOpacity="0.34" />
            <stop offset="55%" stopColor="#FF8A65" stopOpacity="0.11" />
            <stop offset="100%" stopColor="#FF8A65" stopOpacity="0" />
          </radialGradient>
          <linearGradient id={`${uid}-rim`} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#FFD5C6" stopOpacity="0.34" />
            <stop offset="50%" stopColor="#FF8A65" stopOpacity="0.16" />
            <stop offset="100%" stopColor="#FF8A65" stopOpacity="0.36" />
          </linearGradient>
          <linearGradient id={`${uid}-ribbon-back`} x1="15%" y1="20%" x2="88%" y2="85%">
            <stop offset="0%" stopColor="#D66043" />
            <stop offset="52%" stopColor="#B84B34" />
            <stop offset="100%" stopColor="#FF9B7B" />
          </linearGradient>
          <linearGradient id={`${uid}-ribbon-main`} x1="16%" y1="12%" x2="84%" y2="88%">
            <stop offset="0%" stopColor="#FFF1E6" />
            <stop offset="28%" stopColor="#FFC7B0" />
            <stop offset="64%" stopColor="#FF8A65" />
            <stop offset="100%" stopColor="#E66948" />
          </linearGradient>
          <linearGradient id={`${uid}-ribbon-hl`} x1="0%" y1="0%" x2="100%" y2="60%">
            <stop offset="0%" stopColor="#FFF9F4" stopOpacity="0.95" />
            <stop offset="48%" stopColor="#FFD8C7" stopOpacity="0.55" />
            <stop offset="100%" stopColor="#FF8A65" stopOpacity="0" />
          </linearGradient>
        </defs>

        {showBadge && (
          <>
            <rect x="4" y="4" width="120" height="120" rx="28" fill={`url(#${uid}-bg)`} />
            <rect
              x="4.75"
              y="4.75"
              width="118.5"
              height="118.5"
              rx="27.25"
              fill="none"
              stroke={`url(#${uid}-rim)`}
              strokeWidth="1.5"
            />
          </>
        )}

        {/* Warm ambient center aura */}
        <circle cx="64" cy="65" r="46" fill={`url(#${uid}-aura)`} className="ceivi-logo-aura" />

        {/* C-ribbon underside depth fold */}
        <path
          d="M84 35.5C75.5 28.2 61.5 26 48.2 31.8C30.8 39.4 20.5 57.6 24.4 76.2C28.4 95.3 46.8 107.6 66.8 105.4C80.5 103.9 91.2 96.4 96.4 87.2C87.2 94.3 74.8 97.6 62.6 96.6C44.8 95.1 33.4 81.8 34.4 64.4C35.3 48.5 47.4 37.5 63.2 37.2C70.6 37.1 76.4 38.8 81.2 40.9C85.2 42.6 88.2 39.1 84 35.5Z"
          fill={`url(#${uid}-ribbon-back)`}
          opacity="0.88"
        />

        {/* Primary sweeping coral-to-peach 3D C-ribbon + orbital tail */}
        <path
          d="M85.2 31.8C75.8 23.8 60.4 22.2 46.6 28.6C28.2 37.2 18.6 57.2 24 76.6C29.4 96 49.5 106.8 69.8 102.8C86.6 99.5 101.6 87.4 107.8 73.2C109.2 70 107.6 65.4 103.6 62.5C100.6 60.4 96.8 59.6 93.4 60.1C99.5 61.8 103.2 65.4 102.5 70.2C101.3 78.6 86.8 91.6 68.4 94.4C49.6 97.3 34.6 86.2 32.8 69.4C30.9 51.6 43.2 36.2 61.2 34.2C69.2 33.3 75.2 35.4 79.4 38.1C83.8 40.9 89.8 35.8 85.2 31.8Z"
          fill={`url(#${uid}-ribbon-main)`}
        />

        {/* Luminous top specular crest along upper C-curve */}
        <path
          d="M83.6 32.4C74.5 25.1 60 23.9 47.2 30.1C33.6 36.6 25.1 49.6 24.4 64.2C27.2 50.8 36.8 39.6 50.2 34.5C62.2 29.9 73.6 31.4 81.2 35.6C83.6 36.9 85.8 34.2 83.6 32.4Z"
          fill={`url(#${uid}-ribbon-hl)`}
        />
      </svg>

      {/* Layer 2: Center Photo Card with true 3D Y-axis flip (front split card <-> back refined card) */}
      <div
        key={burstKey}
        className="ceivi-logo-card-stage absolute inset-0 pointer-events-none"
        aria-hidden="true"
      >
        <div className="ceivi-logo-card-3d relative w-full h-full">
          {/* FRONT FACE: Left pixelated / Right crisp retouched split photo card */}
          <svg
            viewBox="0 0 128 128"
            width={size}
            height={size}
            className="ceivi-logo-card-face absolute inset-0 w-full h-full"
          >
            <defs>
              <clipPath id={`${uid}-card-clip`}>
                <rect x="38" y="44" width="52" height="40" rx="10" />
              </clipPath>
              <linearGradient id={`${uid}-card-l`} x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#5C3B34" />
                <stop offset="100%" stopColor="#261918" />
              </linearGradient>
              <linearGradient id={`${uid}-card-r`} x1="12%" y1="0%" x2="90%" y2="100%">
                <stop offset="0%" stopColor="#FFE1D2" />
                <stop offset="48%" stopColor="#FFA282" />
                <stop offset="100%" stopColor="#FF7B57" />
              </linearGradient>
              <linearGradient id={`${uid}-mtn-r`} x1="30%" y1="0%" x2="70%" y2="100%">
                <stop offset="0%" stopColor="#FFF7F2" />
                <stop offset="55%" stopColor="#FFCAB5" />
                <stop offset="100%" stopColor="#FF8F6B" />
              </linearGradient>
              <linearGradient id={`${uid}-card-border`} x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#FFF3EC" stopOpacity="0.82" />
                <stop offset="50%" stopColor="#FFB89F" stopOpacity="0.45" />
                <stop offset="100%" stopColor="#FFE4D6" stopOpacity="0.88" />
              </linearGradient>
            </defs>

            <g clipPath={`url(#${uid}-card-clip)`}>
              {/* Left half: dim unretouched + subtle pixel mosaic */}
              <rect x="38" y="44" width="26" height="40" fill={`url(#${uid}-card-l)`} />
              <rect x="57.5" y="47.5" width="6.5" height="6.5" fill="#FFD5C6" opacity="0.26" />
              <rect x="51" y="54" width="6.5" height="6.5" fill="#FFD5C6" opacity="0.34" />
              <rect x="44.5" y="60.5" width="6.5" height="6.5" fill="#FFD5C6" opacity="0.28" />
              <rect x="38" y="67" width="6.5" height="6.5" fill="#FFD5C6" opacity="0.22" />
              <rect x="57.5" y="60.5" width="6.5" height="6.5" fill="#1C1211" opacity="0.35" />
              {/* Left dim mountain silhouette */}
              <path d="M40 84L54.5 67.5L64 75.5V84H40Z" fill="#FF9E7D" opacity="0.46" />
              <rect x="51" y="72.5" width="6.5" height="6.5" fill="#FFD5C6" opacity="0.26" />
              <rect x="57.5" y="77.5" width="6.5" height="6.5" fill="#FFD5C6" opacity="0.18" />

              {/* Right half: crisp radiant retouched dawn card */}
              <rect x="64" y="44" width="26" height="40" fill={`url(#${uid}-card-r)`} />
              {/* Crisp sunlit peak */}
              <path
                d="M64 75.5L74.5 62.5C75.7 61 77.9 61 79.1 62.5L91 77.8V84H64V75.5Z"
                fill={`url(#${uid}-mtn-r)`}
              />
              {/* Warm dawn sun */}
              <circle cx="80.2" cy="55.2" r="4.5" fill="#FFF8F3" />

              {/* Center luminous split beam */}
              <rect x="61.5" y="44" width="5" height="40" fill="#FFF4EC" opacity="0.24" />
              <line x1="64" y1="44" x2="64" y2="84" stroke="#FFF9F5" strokeWidth="1.7" />
            </g>

            {/* Frosted glass card rim */}
            <rect
              x="38.75"
              y="44.75"
              width="50.5"
              height="38.5"
              rx="9.25"
              fill="none"
              stroke={`url(#${uid}-card-border)`}
              strokeWidth="1.5"
            />
          </svg>

          {/* BACK FACE (visible mid-flip at 180deg): fully retouched radiant golden-peach photo */}
          <svg
            viewBox="0 0 128 128"
            width={size}
            height={size}
            className="ceivi-logo-card-face ceivi-logo-card-back absolute inset-0 w-full h-full"
          >
            <defs>
              <clipPath id={`${uid}-back-clip`}>
                <rect x="38" y="44" width="52" height="40" rx="10" />
              </clipPath>
              <linearGradient id={`${uid}-back-sky`} x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#FFF0E5" />
                <stop offset="45%" stopColor="#FFA98A" />
                <stop offset="100%" stopColor="#FF7A55" />
              </linearGradient>
              <linearGradient id={`${uid}-back-mtn`} x1="20%" y1="0%" x2="80%" y2="100%">
                <stop offset="0%" stopColor="#FFF9F4" />
                <stop offset="100%" stopColor="#FF9774" />
              </linearGradient>
            </defs>

            <g clipPath={`url(#${uid}-back-clip)`}>
              <rect x="38" y="44" width="52" height="40" fill={`url(#${uid}-back-sky)`} />
              <circle cx="77" cy="55" r="5.2" fill="#FFFBF8" />
              <path
                d="M38 80L53.5 63.5C54.8 62.1 57 62.2 58.2 63.7L64.5 71.2L73.5 60.8C74.8 59.3 77.1 59.4 78.3 61L91 77.5V84H38V80Z"
                fill={`url(#${uid}-back-mtn)`}
              />
            </g>
            <rect
              x="38.75"
              y="44.75"
              width="50.5"
              height="38.5"
              rx="9.25"
              fill="none"
              stroke="#FFF6F0"
              strokeOpacity="0.88"
              strokeWidth="1.6"
            />
          </svg>
        </div>
      </div>

      {/* Layer 3: Foreground twin 4-point sparkles (twinkle sequentially right after card flip) */}
      <svg
        key={`stars-${burstKey}`}
        viewBox="0 0 128 128"
        width={size}
        height={size}
        className="absolute inset-0 w-full h-full pointer-events-none overflow-visible"
        aria-hidden="true"
      >
        <defs>
          <radialGradient id={`${uid}-star-glow`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#FFF9F4" stopOpacity="0.95" />
            <stop offset="42%" stopColor="#FFD5C6" stopOpacity="0.45" />
            <stop offset="100%" stopColor="#FF8A65" stopOpacity="0" />
          </radialGradient>
        </defs>

        {/* Primary 4-point dawn star */}
        <g className="ceivi-logo-star ceivi-logo-star-main">
          <circle cx="96.5" cy="36" r="14" fill={`url(#${uid}-star-glow)`} opacity="0.6" />
          <path
            d="M96.5 21.5C97.8 29.8 100.7 32.7 109 36C100.7 39.3 97.8 42.2 96.5 50.5C95.2 42.2 92.3 39.3 84 36C92.3 32.7 95.2 29.8 96.5 21.5Z"
            fill="#FFF7F1"
          />
        </g>

        {/* Companion small 4-point sparkle */}
        <g className="ceivi-logo-star ceivi-logo-star-sub">
          <path
            d="M106 45.2C106.7 48.6 107.9 49.8 111.3 50.5C107.9 51.2 106.7 52.4 106 55.8C105.3 52.4 104.1 51.2 100.7 50.5C104.1 49.8 105.3 48.6 106 45.2Z"
            fill="#FFE0D1"
          />
        </g>
      </svg>
    </span>
  );
};
