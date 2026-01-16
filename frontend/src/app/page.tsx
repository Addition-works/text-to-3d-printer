'use client';

import { useState } from 'react';
import { SubmitForm } from '@/components/SubmitForm';
import { createJob } from '@/lib/api';

export default function Home() {
  const [isLoading, setIsLoading] = useState(false);
  const [submitted, setSubmitted] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [email, setEmail] = useState('');

  const handleSubmit = async (prompt: string, userEmail: string, referenceImage?: string) => {
    setIsLoading(true);
    setEmail(userEmail);

    try {
      const response = await createJob({ prompt, email: userEmail, reference_image: referenceImage });
      setJobId(response.job_id);
      setSubmitted(true);
    } finally {
      setIsLoading(false);
    }
  };

  if (submitted && jobId) {
    return (
      <div className="card text-center">
        <div className="w-16 h-16 mx-auto mb-4 bg-green-100 dark:bg-green-900/30 rounded-full flex items-center justify-center">
          <svg
            className="w-8 h-8 text-green-600 dark:text-green-400"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M5 13l4 4L19 7"
            />
          </svg>
        </div>

        <h2 className="text-2xl font-bold text-gray-800 dark:text-gray-100 mb-2">
          Request Submitted!
        </h2>

        <p className="text-gray-600 dark:text-gray-400 mb-6">
          We&apos;ll email you at <strong>{email}</strong> when your 3D model is
          ready. This usually takes 2-5 minutes.
        </p>

        <div className="bg-gray-50 dark:bg-gray-700/50 rounded-lg p-4 mb-6">
          <p className="text-sm text-gray-500 dark:text-gray-400">
            Job ID: <code className="font-mono">{jobId}</code>
          </p>
        </div>

        <p className="text-sm text-gray-500 dark:text-gray-400 mb-6">
          You can safely close this browser tab now. Check your email for the
          link to view your 3D model.
        </p>

        <button
          onClick={() => {
            setSubmitted(false);
            setJobId(null);
          }}
          className="btn-secondary"
        >
          Create Another
        </button>
      </div>
    );
  }

  return (
    <div className="card">
      <div className="mb-6">
        <h2 className="text-xl font-semibold text-gray-800 dark:text-gray-100 mb-2">
          Describe Your Object
        </h2>
        <p className="text-gray-600 dark:text-gray-400">
          Enter a description of the 3D object you want to create. Our AI will
          generate it and send you an email when it&apos;s ready.
        </p>
      </div>

      <SubmitForm onSubmit={handleSubmit} isLoading={isLoading} />

      <div className="mt-8 pt-6 border-t border-gray-200 dark:border-gray-700">
        <h3 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-3">
          Tips for best results:
        </h3>
        <ul className="text-sm text-gray-500 dark:text-gray-400 space-y-1">
          <li>Describe a single, solid object</li>
          <li>Simple shapes tend to work better</li>
          <li>Avoid very thin or delicate structures</li>
          <li>Include details about colors and textures</li>
        </ul>
      </div>
    </div>
  );
}
