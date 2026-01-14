'use client';

import { useState } from 'react';

interface SubmitFormProps {
  onSubmit: (prompt: string, email: string) => Promise<void>;
  isLoading: boolean;
}

export function SubmitForm({ onSubmit, isLoading }: SubmitFormProps) {
  const [prompt, setPrompt] = useState('');
  const [email, setEmail] = useState('');
  const [error, setError] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');

    // Basic validation
    if (!prompt.trim()) {
      setError('Please enter a description');
      return;
    }
    if (!email.trim()) {
      setError('Please enter your email');
      return;
    }
    // Basic email format check: something@something.something
    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    if (!emailRegex.test(email)) {
      setError('Please enter a valid email address');
      return;
    }

    try {
      await onSubmit(prompt.trim(), email.trim());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong');
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <div>
        <label
          htmlFor="prompt"
          className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2"
        >
          What do you want to create?
        </label>
        <textarea
          id="prompt"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="e.g., a ceramic coffee mug with geometric patterns"
          className="input-field min-h-[100px] resize-none"
          disabled={isLoading}
          maxLength={500}
        />
        <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
          {prompt.length}/500 characters
        </p>
      </div>

      <div>
        <label
          htmlFor="email"
          className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2"
        >
          Email address
        </label>
        <input
          type="email"
          id="email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          placeholder="your@email.com"
          className="input-field"
          disabled={isLoading}
        />
        <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
          We&apos;ll email you when your 3D model is ready
        </p>
      </div>

      {error && (
        <div className="p-4 bg-red-50 dark:bg-red-900/30 border border-red-200 dark:border-red-800 rounded-lg">
          <p className="text-red-600 dark:text-red-400 text-sm">{error}</p>
        </div>
      )}

      <button
        type="submit"
        disabled={isLoading}
        className="btn-primary w-full"
      >
        {isLoading ? (
          <span className="flex items-center justify-center gap-2">
            <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24">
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
            Submitting...
          </span>
        ) : (
          'Generate 3D Model'
        )}
      </button>
    </form>
  );
}
