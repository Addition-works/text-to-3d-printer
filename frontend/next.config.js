/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Allow images from GCS
  images: {
    remotePatterns: [
      {
        protocol: 'https',
        hostname: 'storage.googleapis.com',
      },
    ],
  },
  // Proxy API requests through Vercel to avoid mixed content (HTTPS -> HTTP)
  async rewrites() {
    return [
      {
        source: '/api/:path*',
        destination: 'http://34.56.163.101:8080/api/:path*',
      },
      {
        source: '/health',
        destination: 'http://34.56.163.101:8080/health',
      },
    ];
  },
};

module.exports = nextConfig;
