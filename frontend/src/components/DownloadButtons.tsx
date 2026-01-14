'use client';

interface DownloadButtonsProps {
  glbUrl?: string;
  threemfUrl?: string;
  threemfPrintableUrl?: string;
}

export function DownloadButtons({
  glbUrl,
  threemfUrl,
  threemfPrintableUrl,
}: DownloadButtonsProps) {
  return (
    <div className="space-y-4">
      <h3 className="text-lg font-semibold text-gray-800 dark:text-gray-200">
        Download Files
      </h3>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        {glbUrl && (
          <a
            href={glbUrl}
            download="model.glb"
            className="btn-secondary flex items-center justify-center gap-2 text-center"
          >
            <svg
              className="w-5 h-5"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4"
              />
            </svg>
            GLB (3D Preview)
          </a>
        )}

        {threemfUrl && (
          <a
            href={threemfUrl}
            download="model.3mf"
            className="btn-secondary flex items-center justify-center gap-2 text-center"
          >
            <svg
              className="w-5 h-5"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4"
              />
            </svg>
            3MF (Original)
          </a>
        )}

        {threemfPrintableUrl && (
          <a
            href={threemfPrintableUrl}
            download="model_printable.3mf"
            className="btn-primary flex items-center justify-center gap-2 text-center"
          >
            <svg
              className="w-5 h-5"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4"
              />
            </svg>
            3MF (Print-Ready)
          </a>
        )}
      </div>

      <div className="text-sm text-gray-500 dark:text-gray-400 space-y-2">
        <p>
          <strong>GLB:</strong> For viewing and sharing in 3D viewers
        </p>
        <p>
          <strong>3MF Original:</strong> Direct export with colors preserved
        </p>
        <p>
          <strong>3MF Print-Ready:</strong> Mesh repairs applied (recommended for
          printing)
        </p>
      </div>
    </div>
  );
}
