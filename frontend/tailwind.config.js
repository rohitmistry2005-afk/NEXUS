/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Noto Sans"', 'ui-sans-serif', 'system-ui', 'sans-serif'],
      },
      colors: {
        nexus: {
          bg: '#0B101B',
          surface: '#111827',
          panel: '#172033',
          border: '#25314D',
          accent: '#38BDF8',
          accentStrong: '#0284C7',
          emerald: '#10B981',
          amber: '#F59E0B',
          rose: '#F43F5E',
        },
      },
    },
  },
  plugins: [],
};
