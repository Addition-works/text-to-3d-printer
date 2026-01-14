'use client';

import { useEffect } from 'react';

// Declare the model-viewer custom element type
declare global {
  namespace JSX {
    interface IntrinsicElements {
      'model-viewer': React.DetailedHTMLProps<
        React.HTMLAttributes<HTMLElement> & {
          src?: string;
          alt?: string;
          poster?: string;
          'camera-controls'?: boolean | '';
          'auto-rotate'?: boolean | '';
          'shadow-intensity'?: string;
          'environment-image'?: string;
          exposure?: string;
          'field-of-view'?: string;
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
  useEffect(() => {
    // Dynamically import model-viewer (only runs on client)
    import('@google/model-viewer');
  }, []);

  return (
    <div className="w-full rounded-xl overflow-hidden shadow-lg">
      <model-viewer
        src={src}
        alt={alt}
        poster={poster}
        camera-controls=""
        auto-rotate=""
        shadow-intensity="1"
        environment-image="neutral"
        exposure="1"
        field-of-view="30deg"
        style={{
          width: '100%',
          height: '500px',
          backgroundColor: '#1f2937',
        }}
      />
    </div>
  );
}
