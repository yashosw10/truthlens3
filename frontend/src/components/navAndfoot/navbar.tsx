"use client";

import { useRef, useState } from "react";

export default function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);
  const navFileInputRef = useRef<HTMLInputElement>(null);

  function handleNavFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.type !== "image/jpeg") {
      alert("Only JPEG / JPG images are accepted.");
      e.target.value = "";
      return;
    }
    // Notify page.tsx via a custom event so the dropzone picks it up
    window.dispatchEvent(
      new CustomEvent("truthlense:filePicked", { detail: file }),
    );
    e.target.value = "";
  }

  function openFilePicker() {
    navFileInputRef.current?.click();
  }

  return (
    <nav className="p-4 relative z-50">
      <div className="container mx-auto">
        {/* top row — always visible */}
        <div className="flex items-center justify-between">
          {/* logo links back to home */}
          <div className="text-white font-bold">
            <a href="/">
              <img
                src="/images/BIT_Logo.png"
                alt="BIT Logo"
                className="h-10 w-10"
              />
            </a>
          </div>

          {/* nav links — hidden on mobile, show as a pill on md+ */}
          <div className="hidden md:flex space-x-4 bg-gray-800/40 rounded-3xl bg-clip-padding backdrop-filter backdrop-blur-sm px-1 py-1.5">
            <div className="hover:bg-gray-50/10 rounded-3xl px-4 py-1 transition-colors duration-300">
              <a href="/" className="text-white text-1xl">
                Home
              </a>
            </div>
            <div className="hover:bg-gray-50/10 rounded-3xl px-4 py-1 transition-colors duration-300">
              <a href="#about" className="text-white text-1xl">
                About
              </a>
            </div>
            <div className="hover:bg-gray-50/10 rounded-3xl px-4 py-1 transition-colors duration-300">
              <a href="#contact" className="text-white text-1xl">
                Contact
              </a>
            </div>
            <div className="hover:bg-gray-50/10 rounded-3xl px-4 py-1 transition-colors duration-300">
              <a href="/about-team" className="text-white text-1xl">
                About Team
              </a>
            </div>
          </div>

          {/* CTA button — desktop only */}
          <div className="hidden md:block button-container">
            <button
              id="navbar-use-btn"
              className="button cursor-pointer px-4 z-30 py-1 bg-white rounded-md text-black relative font-semibold after:-z-20 after:absolute after:h-1 after:w-1 after:bg-gray-400 after:left-5 overflow-hidden after:bottom-0 after:translate-y-full after:rounded-md hover:after:scale-[300] after:hover:transition-all after:transition-all after:duration-700 transition-all duration-50 text-1xl"
              onClick={openFilePicker}
            >
              Use
            </button>
          </div>

          {/* hamburger icon — mobile only, animates into an X when open */}
          <button
            className="md:hidden flex flex-col justify-center items-center gap-1.5 p-2 rounded-lg text-white hover:bg-gray-700/50 transition-colors duration-200"
            onClick={() => setMenuOpen((prev) => !prev)}
            aria-label="Toggle menu"
          >
            <span
              className={`block w-6 h-0.5 bg-white transition-all duration-300 ${menuOpen ? "rotate-45 translate-y-2" : ""}`}
            />
            <span
              className={`block w-6 h-0.5 bg-white transition-all duration-300 ${menuOpen ? "opacity-0" : ""}`}
            />
            <span
              className={`block w-6 h-0.5 bg-white transition-all duration-300 ${menuOpen ? "-rotate-45 -translate-y-2" : ""}`}
            />
          </button>
        </div>

        {/* mobile dropdown — slides in/out via max-height transition */}
        <div
          className={`md:hidden overflow-hidden transition-all duration-300 ease-in-out ${
            menuOpen ? "max-h-60 opacity-100 mt-3" : "max-h-0 opacity-0"
          }`}
        >
          <div className="flex flex-col gap-1 bg-gray-800/80 backdrop-blur-sm rounded-2xl px-4 py-3">
            <a
              href="/"
              className="text-white py-2 px-3 rounded-xl hover:bg-gray-700/50 transition-colors duration-200"
              onClick={() => setMenuOpen(false)} // close menu on nav
            >
              Home
            </a>
            <a
              href="#about"
              className="text-white py-2 px-3 rounded-xl hover:bg-gray-700/50 transition-colors duration-200"
              onClick={() => setMenuOpen(false)}
            >
              About
            </a>
            <a
              href="#contact"
              className="text-white py-2 px-3 rounded-xl hover:bg-gray-700/50 transition-colors duration-200"
              onClick={() => setMenuOpen(false)}
            >
              Contact
            </a>
            {/* Use button in mobile menu */}
            <button
              id="navbar-use-btn-mobile"
              className="text-left text-white py-2 px-3 rounded-xl hover:bg-gray-700/50 transition-colors duration-200 font-semibold"
              onClick={() => {
                setMenuOpen(false);
                openFilePicker();
              }}
            >
              Use
            </button>
          </div>
        </div>
      </div>

      {/* Hidden file input — same JPEG filter as the dropzone */}
      <input
        ref={navFileInputRef}
        id="navbar-file-input"
        type="file"
        accept=".jpg,.jpeg,image/jpeg"
        className="hidden"
        onChange={handleNavFileChange}
      />
    </nav>
  );
}