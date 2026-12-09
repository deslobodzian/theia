import type {SVGProps} from 'react';

type IconProps = SVGProps<SVGSVGElement> & {
  size?: number;
};

function baseProps(size = 16, rest: SVGProps<SVGSVGElement> = {}) {
  return {
    width: size,
    height: size,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 2,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true as const,
    focusable: 'false' as const,
    ...rest,
  };
}

export function IconCheckCircle({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <circle cx="12" cy="12" r="9.5" />
      <path d="M8.5 12.2 11 14.7 15.8 9.6" />
    </svg>
  );
}

export function IconAlertTriangle({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M10.3 3.6 2.2 18a1.9 1.9 0 0 0 1.7 2.8h16.2a1.9 1.9 0 0 0 1.7-2.8L13.7 3.6a1.9 1.9 0 0 0-3.4 0Z" />
      <path d="M12 9v4.5" />
      <circle cx="12" cy="17" r="0.7" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconXOctagon({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <polygon points="7.86 2.5 16.14 2.5 21.5 7.86 21.5 16.14 16.14 21.5 7.86 21.5 2.5 16.14 2.5 7.86 7.86 2.5" />
      <path d="m9 9 6 6" />
      <path d="m15 9-6 6" />
    </svg>
  );
}

export function IconLock({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <rect x="4.5" y="11" width="15" height="10" rx="2" />
      <path d="M8 11V7.5a4 4 0 0 1 8 0V11" />
    </svg>
  );
}

export function IconUnlock({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <rect x="4.5" y="11" width="15" height="10" rx="2" />
      <path d="M8 11V7.5a4 4 0 0 1 7.6-1.7" />
    </svg>
  );
}

export function IconThermometer({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M14 14.76V5a2 2 0 0 0-4 0v9.76a4 4 0 1 0 4 0Z" />
      <circle cx="12" cy="17.5" r="1.4" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconClock({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <circle cx="12" cy="12" r="9.5" />
      <path d="M12 7v5l3.5 2" />
    </svg>
  );
}

export function IconWifi({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M2.5 8.5a14 14 0 0 1 19 0" />
      <path d="M6 12.2a9 9 0 0 1 12 0" />
      <path d="M9.5 16a4 4 0 0 1 5 0" />
      <circle cx="12" cy="19.5" r="1" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconWifiOff({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M2.5 2.5 21.5 21.5" />
      <path d="M8.5 5.4a14 14 0 0 1 13 3.1" />
      <path d="M2.5 8.5a14 14 0 0 1 4.2-2.6" />
      <path d="M12.5 9.8a9 9 0 0 1 5.5 2.4" />
      <path d="M6 12.2a9 9 0 0 1 3.7-2" />
      <path d="M9.5 16a4 4 0 0 1 5 0" />
      <circle cx="12" cy="19.5" r="1" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconCamera({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M3 8a2 2 0 0 1 2-2h2.2l1.6-2h6.4l1.6 2H19a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8Z" />
      <circle cx="12" cy="13" r="3.5" />
    </svg>
  );
}

export function IconCameraOff({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M2.5 2.5 21.5 21.5" />
      <path d="M19 6h-2.2l-1.6-2H9.6" />
      <path d="M21 16.5V8a2 2 0 0 0-2-2" />
      <path d="M3 8v10a2 2 0 0 0 2 2h12" />
      <path d="M9.5 9.5a3.5 3.5 0 0 0 5 5" />
    </svg>
  );
}

export function IconSave({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2Z" />
      <path d="M17 21v-7H7v7" />
      <path d="M7 3v5h8" />
    </svg>
  );
}

export function IconDownload({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M12 3v12" />
      <path d="m7.5 10.5 4.5 4.5 4.5-4.5" />
      <path d="M4 19h16" />
    </svg>
  );
}

export function IconUpload({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M12 15V3" />
      <path d="m7.5 7.5 4.5-4.5 4.5 4.5" />
      <path d="M4 19h16" />
    </svg>
  );
}

export function IconSun({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2.5v2" />
      <path d="M12 19.5v2" />
      <path d="m4.9 4.9 1.4 1.4" />
      <path d="m17.7 17.7 1.4 1.4" />
      <path d="M2.5 12h2" />
      <path d="M19.5 12h2" />
      <path d="m4.9 19.1 1.4-1.4" />
      <path d="m17.7 6.3 1.4-1.4" />
    </svg>
  );
}

export function IconMoon({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11Z" />
    </svg>
  );
}

export function IconCrosshair({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <circle cx="12" cy="12" r="7.5" />
      <path d="M12 2.5v4" />
      <path d="M12 17.5v4" />
      <path d="M2.5 12h4" />
      <path d="M17.5 12h4" />
    </svg>
  );
}

export function IconCopy({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </svg>
  );
}

export function IconGrid({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <rect x="3" y="3" width="7.5" height="7.5" rx="1" />
      <rect x="13.5" y="3" width="7.5" height="7.5" rx="1" />
      <rect x="3" y="13.5" width="7.5" height="7.5" rx="1" />
      <rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1" />
    </svg>
  );
}

export function IconSliders({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M4 7h16" />
      <path d="M4 17h16" />
      <circle cx="9" cy="7" r="2.2" fill="var(--surface)" />
      <circle cx="15" cy="17" r="2.2" fill="var(--surface)" />
    </svg>
  );
}

export function IconMap({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <polygon points="3 6 9 3.5 15 6 21 3.5 21 18 15 20.5 9 18 3 20.5 3 6" />
      <path d="M9 3.5V18" />
      <path d="M15 6v14.5" />
    </svg>
  );
}

export function IconArchive({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <rect x="3" y="4" width="18" height="4.5" rx="1" />
      <path d="M5 8.5V19a1.5 1.5 0 0 0 1.5 1.5h11A1.5 1.5 0 0 0 19 19V8.5" />
      <path d="M10 13h4" />
    </svg>
  );
}

export function IconRefresh({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M20 6v5h-5" />
      <path d="M4 18v-5h5" />
      <path d="M19.5 11A7.5 7.5 0 0 0 6.3 6.8L4 9" />
      <path d="M4.5 13a7.5 7.5 0 0 0 13.2 4.2L20 15" />
    </svg>
  );
}

export function IconTrash({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M3 6h18" />
      <path d="M8 6V4a1.5 1.5 0 0 1 1.5-1.5h5A1.5 1.5 0 0 1 16 4v2" />
      <path d="M19 6v13a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />
      <path d="M10 11v6" />
      <path d="M14 11v6" />
    </svg>
  );
}

export function IconPrinter({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M6 9V3h12v6" />
      <path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2" />
      <rect x="6" y="14" width="12" height="7" rx="1" />
    </svg>
  );
}

export function IconPause({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <rect x="6" y="4" width="4" height="16" rx="1" />
      <rect x="14" y="4" width="4" height="16" rx="1" />
    </svg>
  );
}

export function IconPlay({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <polygon points="6 4 20 12 6 20 6 4" />
    </svg>
  );
}

/** Crisp geometric eye/aperture brand emblem for Theia. */
export function IconTheiaMark({size = 18, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <path d="M2.5 12s3.8-6 9.5-6 9.5 6 9.5 6-3.8 6-9.5 6-9.5-6-9.5-6Z" />
      <circle cx="12" cy="12" r="3.2" />
      <circle cx="12" cy="12" r="1" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconSettings({size = 16, ...rest}: IconProps) {
  return (
    <svg {...baseProps(size, rest)}>
      <circle cx="12" cy="12" r="3" />
      <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c0 .67.4 1.28 1.02 1.54.15.06.32.1.49.1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z" />
    </svg>
  );
}

/** Distinct geometric marker swatch per camera index (color + shape, never color alone). */
export function CameraMarkerSwatch({index, color}: {index: number; color: string}) {
  const shape = index % 4;
  return (
    <svg
      width={14}
      height={14}
      viewBox="0 0 16 16"
      aria-hidden="true"
      focusable="false"
      className="cam-swatch"
    >
      {shape === 0 && <circle cx="8" cy="8" r="5.5" fill={color} stroke="currentColor" strokeWidth="1.2" />}
      {shape === 1 && <polygon points="8,2 14.5,13.5 1.5,13.5" fill={color} stroke="currentColor" strokeWidth="1.2" />}
      {shape === 2 && <rect x="2.5" y="2.5" width="11" height="11" fill={color} stroke="currentColor" strokeWidth="1.2" />}
      {shape === 3 && <polygon points="8,1.5 14.5,8 8,14.5 1.5,8" fill={color} stroke="currentColor" strokeWidth="1.2" />}
    </svg>
  );
}

/** Inline SVG WPILib NWU Robot Coordinate Diagram for Camera Extrinsics */
export function WpiAxisDiagram() {
  return (
    <figure className="axis-diagram-card">
      <svg
        role="img"
        aria-labelledby="wpi-axis-title wpi-axis-desc"
        viewBox="0 0 320 210"
        className="wpi-axis-svg"
      >
        <title id="wpi-axis-title">WPILib NWU Robot-to-Camera Coordinate Convention</title>
        <desc id="wpi-axis-desc">
          Isometric robot frame showing +X forward toward robot nose, +Y to robot left, +Z straight up from floor. Positive pitch tilts the camera lens downward toward the floor; positive yaw rotates counter-clockwise looking from above; positive roll banks clockwise looking forward.
        </desc>

        {/* Robot chassis isometric outline */}
        <polygon
          points="82,140 176,162 238,128 144,106"
          className="axis-chassis-fill"
        />
        <polygon
          points="82,140 176,162 176,174 82,152"
          className="axis-chassis-side"
        />
        <polygon
          points="176,162 238,128 238,140 176,174"
          className="axis-chassis-side"
        />

        {/* Front bumper indicator */}
        <line x1="176" y1="162" x2="238" y2="128" className="axis-front-edge" />
        <text x="214" y="160" className="axis-note">FRONT</text>

        {/* Origin dot at robot center on floor */}
        <circle cx="160" cy="134" r="4" className="axis-origin" />

        {/* +X Forward axis (Red/Fault ink for clear distinction) */}
        <line x1="160" y1="134" x2="262" y2="158" className="axis-x" />
        <polygon points="270,160 256,151 259,163" className="axis-x-head" />
        <text x="242" y="180" className="axis-label axis-label-x">+X Forward</text>

        {/* +Y Left axis (Operational Green) */}
        <line x1="160" y1="134" x2="96" y2="96" className="axis-y" />
        <polygon points="88,91 102,94 96,104" className="axis-y-head" />
        <text x="14" y="96" className="axis-label axis-label-y">+Y Left</text>

        {/* +Z Up axis (Primary Blue) */}
        <line x1="160" y1="134" x2="160" y2="34" className="axis-z" />
        <polygon points="160,24 154,38 166,38" className="axis-z-head" />
        <text x="170" y="34" className="axis-label axis-label-z">+Z Up</text>

        {/* Yaw CCW arrow around +Z */}
        <path d="M 142 54 A 22 10 0 1 0 178 54" className="axis-arc" />
        <polygon points="178,54 170,51 174,59" className="axis-arc-head" />
        <text x="184" y="57" className="axis-sub">+Yaw (CCW)</text>

        {/* Pitch down indicator near camera lens */}
        <rect x="202" y="106" width="20" height="14" rx="2" className="axis-cam-box" />
        <line x1="222" y1="113" x2="256" y2="127" className="axis-pitch-ray" />
        <path d="M 240 103 A 20 20 0 0 1 245 122" className="axis-pitch-arc" />
        <polygon points="245,124 240,116 249,117" className="axis-pitch-head" />
        <text x="312" y="96" textAnchor="end" className="axis-sub-bold">+Pitch = Tilt DOWN</text>

        {/* Roll arrow note */}
        <text x="14" y="198" className="axis-footer">
          Right-hand NWU rule · Origin: Robot center on carpet (Z = 0 m)
        </text>
      </svg>
      <figcaption className="axis-caption">
        <strong>WPILib NWU:</strong> +X forward, +Y left, +Z up. <strong>Positive pitch tilts down</strong> toward the floor; positive yaw turns counter-clockwise from above.
      </figcaption>
    </figure>
  );
}
