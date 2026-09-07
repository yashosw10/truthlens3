export default function Footer() {
  return (
    <footer className="bg-gray-900 mt-4">
      <div className="w-full max-w-screen-xl mx-auto p-4 md:py-8">
        <div className="sm:flex sm:items-center sm:justify-between">
          <a
            href="/"
            className="flex items-center mb-4 sm:mb-0 space-x-3 rtl:space-x-reverse"
          >
            <img src="/images/BIT_Logo.png" className="h-7" alt="BIT Logo" />
            <span className="text-heading self-center text-2xl font-semibold whitespace-nowrap">
              TruthLens
            </span>
          </a>
          <ul className="flex flex-wrap items-center mb-6 text-sm font-medium text-body sm:mb-0">
            <li>
              <a href="#home" className="hover:underline me-4 md:me-6">
                Home
              </a>
            </li>
            <li>
              <a href="#about" className="hover:underline me-4 md:me-6">
                About
              </a>
            </li>
            <li>
              <a href="/" className="hover:underline me-4 md:me-6">
                Privacy Policy
              </a>
            </li>
            <li>
              <a href="/" className="hover:underline me-4 md:me-6">
                Licensing
              </a>
            </li>
            <li>
              <a href="#contact" className="hover:underline me-4 md:me-6">
                Contact
              </a>
            </li>
            <li>
              <a href="/about-team" className="hover:underline">
                About Team
              </a>
            </li>
          </ul>
        </div>
      </div>
    </footer>
  );
}