'use client';

import { useEffect, useState } from 'react';
import { useParams } from 'next/navigation';
import { ModelViewer } from '@/components/ModelViewer';
import { getJob, getFileProxyUrl } from '@/lib/api';
import type { JobResponse } from '@/lib/types';

export default function ViewPage() {
  const params = useParams();
  const jobId = params.jobId as string;

  const [job, setJob] = useState<JobResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!jobId) return;

    const fetchJob = async () => {
      try {
        const data = await getJob(jobId);
        setJob(data);

        // If still processing, poll for updates
        if (data.status === 'queued' || data.status === 'processing') {
          setTimeout(fetchJob, 3000); // Poll every 3 seconds
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load job');
      } finally {
        setLoading(false);
      }
    };

    fetchJob();
  }, [jobId]);

  if (loading) {
    return (
      <div className="card text-center py-12">
        <svg
          className="animate-spin h-12 w-12 mx-auto text-indigo-500"
          viewBox="0 0 24 24"
        >
          <circle
            className="opacity-25"
            cx="12"
            cy="12"
            r="10"
            stroke="currentColor"
            strokeWidth="4"
            fill="none"
          />
          <path
            className="opacity-75"
            fill="currentColor"
            d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
          />
        </svg>
        <p className="mt-4 text-gray-600 dark:text-gray-400">Loading...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="card text-center py-12">
        <div className="w-16 h-16 mx-auto mb-4 bg-red-100 dark:bg-red-900/30 rounded-full flex items-center justify-center">
          <svg
            className="w-8 h-8 text-red-600 dark:text-red-400"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M6 18L18 6M6 6l12 12"
            />
          </svg>
        </div>
        <h2 className="text-xl font-bold text-gray-800 dark:text-gray-100 mb-2">
          Error
        </h2>
        <p className="text-gray-600 dark:text-gray-400">{error}</p>
      </div>
    );
  }

  if (!job) {
    return (
      <div className="card text-center py-12">
        <h2 className="text-xl font-bold text-gray-800 dark:text-gray-100 mb-2">
          Job Not Found
        </h2>
        <p className="text-gray-600 dark:text-gray-400">
          This job may have expired or doesn&apos;t exist.
        </p>
      </div>
    );
  }

  // Job is still processing
  if (job.status === 'queued' || job.status === 'processing') {
    const progress = job.progress;
    const stageLabels: Record<string, string> = {
      image_generation: 'Generating image...',
      reconstruction: 'Creating 3D model...',
      conversion: 'Converting to print format...',
      uploading: 'Uploading files...',
      sending_email: 'Sending notification...',
    };

    return (
      <div className="card">
        <h2 className="text-xl font-bold text-gray-800 dark:text-gray-100 mb-4">
          Processing Your Model
        </h2>

        <div className="mb-6">
          <div className="flex justify-between text-sm text-gray-600 dark:text-gray-400 mb-2">
            <span>{progress ? stageLabels[progress.stage] : 'Starting...'}</span>
            <span>{progress?.percent ?? 0}%</span>
          </div>
          <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-3">
            <div
              className="bg-gradient-to-r from-indigo-500 to-purple-600 h-3 rounded-full transition-all duration-500"
              style={{ width: `${progress?.percent ?? 0}%` }}
            />
          </div>
        </div>

        <div className="bg-gray-50 dark:bg-gray-700/50 rounded-lg p-4">
          <p className="text-sm text-gray-500 dark:text-gray-400">
            <strong>Prompt:</strong> {job.prompt}
          </p>
        </div>

        <p className="mt-4 text-sm text-gray-500 dark:text-gray-400">
          This page will automatically update when your model is ready.
        </p>
      </div>
    );
  }

  // Job failed
  if (job.status === 'failed') {
    return (
      <div className="card">
        <div className="text-center mb-6">
          <div className="w-16 h-16 mx-auto mb-4 bg-red-100 dark:bg-red-900/30 rounded-full flex items-center justify-center">
            <svg
              className="w-8 h-8 text-red-600 dark:text-red-400"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M6 18L18 6M6 6l12 12"
              />
            </svg>
          </div>
          <h2 className="text-xl font-bold text-gray-800 dark:text-gray-100 mb-2">
            Generation Failed
          </h2>
        </div>

        <div className="bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg p-4 mb-6">
          <p className="text-red-600 dark:text-red-400 text-sm">
            {job.error || 'An unknown error occurred'}
          </p>
        </div>

        <div className="bg-gray-50 dark:bg-gray-700/50 rounded-lg p-4">
          <p className="text-sm text-gray-500 dark:text-gray-400">
            <strong>Prompt:</strong> {job.prompt}
          </p>
        </div>

        <div className="mt-6 text-center">
          <a href="/" className="btn-primary">
            Try Again
          </a>
        </div>
      </div>
    );
  }

  // Job completed - show the 3D model
  // Use proxy URLs to avoid CORS issues with direct GCS access
  const glbProxyUrl = getFileProxyUrl(jobId, 'model.glb');
  const thumbnailProxyUrl = getFileProxyUrl(jobId, 'thumbnail.png');

  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-xl font-bold text-gray-800 dark:text-gray-100 mb-4">
          Your 3D Model
        </h2>

        <div className="bg-gray-50 dark:bg-gray-700/50 rounded-lg p-4 mb-6">
          <p className="text-sm text-gray-500 dark:text-gray-400">
            <strong>Prompt:</strong> {job.prompt}
          </p>
        </div>

        {job.files?.glb && (
          <ModelViewer
            src={glbProxyUrl}
            alt={job.prompt}
            poster={thumbnailProxyUrl}
          />
        )}
      </div>

      <div className="text-center">
        <a href="/" className="btn-secondary">
          Create Another Model
        </a>
      </div>
    </div>
  );
}
