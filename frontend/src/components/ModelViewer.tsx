'use client';

// Declare the model-viewer custom element type
// Script is loaded globally via layout.tsx
declare global {
  namespace JSX {
    interface IntrinsicElements {
      'model-viewer': React.DetailedHTMLProps<
        React.HTMLAttributes<HTMLElement> & {
          src?: string;
          alt?: string;
          poster?: string;
          'camera-controls'?: boolean | string;
          'auto-rotate'?: boolean | string;
          'shadow-intensity'?: string;
          'environment-image'?: string;
          exposure?: string;
          'field-of-view'?: string;
          'touch-action'?: string;
          'interaction-prompt'?: string;
        },
        HTMLElement
      >;
    }
  }
}

interface ModelViewerProps {
  src: string;
  alt?: string;
  poster?: string;
}

export function ModelViewer({ src, alt = '3D Model', poster }: ModelViewerProps) {
  return (
    <div className="w-full rounded-xl overflow-hidden shadow-lg">
      <model-viewer
        src={src}
        alt={alt}
        poster={poster}
        camera-controls="true"
        auto-rotate="true"
        shadow-intensity="1"
        environment-image="neutral"
        exposure="1"
        field-of-view="30deg"
        touch-action="pan-y"
        interaction-prompt="auto"
        style={{
          width: '100%',
          height: '500px',
          backgroundColor: '#1f2937',
        }}
      />
    </div>
  );
}
