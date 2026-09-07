"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";
import ImageUpload from "../components/upload/ImageUpload";

export default function Home() {
  const [submitHoRhaH, setsubmitHoRhaH] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");

  // --- Image dropzone state ---

  // --- Contact form ---
  async function formSubmitSambhalo(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();

    const sheetsEndpoint = process.env.NEXT_PUBLIC_GOOGLE_SHEETS_URL;

    if (
      !sheetsEndpoint ||
      !sheetsEndpoint.includes("script.google.com/macros/s/")
    ) {
      setStatusMsg(
        "Error: Google Sheets URL is missing or wrong. Check your .env file.",
      );
      return;
    }

    setsubmitHoRhaH(true);
    setStatusMsg("");

    const formElement = e.currentTarget;
    const formData = new FormData(formElement);

    const payload = new URLSearchParams();
    payload.append("name", formData.get("name")?.toString() || "");
    payload.append("email", formData.get("email")?.toString() || "");
    payload.append("message", formData.get("message")?.toString() || "");

    try {
      await fetch(sheetsEndpoint, {
        method: "POST",
        mode: "no-cors",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: payload,
      });
      formElement.reset();
      setStatusMsg("Message sent! Thanks.");
    } catch (err) {
      console.error("Something went wrong:", err);
      setStatusMsg("Couldn't send the message. Try again in a sec?");
    } finally {
      setsubmitHoRhaH(false);
    }
  }

  return (
    // ABHI BHI AI GENERATED AA RHA H LODA
    <main className="flex-1 p-4">
      {/* Hero section */}
      <div className="container mx-auto mb-8 flex flex-col md:flex-row md:h-[calc(100vh-6.5rem)] gap-6">
        <div className="mb-4 md:mb-8 md:w-md shrink-0">
          <h1 className="text-4xl sm:text-5xl font-bold text-white">
            TruthLens
          </h1>
          <p className="text-lg sm:text-xl text-gray-300 mt-4">
            Multimodal AI Image Authenticity Analyzer
          </p>
        </div>

        {/* Image upload section */}
        <ImageUpload />
        
      </div>

      <div id="about" className="container mx-auto">
        <h2 className="text-2xl sm:text-3xl font-bold text-white">
          About TruthLens
        </h2>
        {/* Ye paragraph AI flag ho sakta h */}
        <p className="text-md text-gray-300 mt-4 text-justify">
          <b>TruthLens</b> is an advanced digital image forensics platform
          designed to combat the proliferation of photorealistic, AI-generated
          images. Instead of relying on fragile binary "Real or Fake"
          classification that often fails in production, TruthLens is built as a
          decoupled, stateless client-server system designed to withstand social
          media compression and decontextualization. Files are processed
          server-side through two parallel evaluation streams. The first is a
          multimodal machine learning forensics pipeline analyzing three
          independent representations simultaneously: raw spatial RGB pixels,
          frequency-domain grid anomalies via 2D Fast Fourier Transform (FFT),
          and structural deviations via a Gaussian noise residual branch. The
          second stream is a deterministic provenance layer that inspects the
          file for C2PA Content Credentials, active watermarks, and
          cryptographic EXIF metadata. Finally, a calibrated logic aggregator
          weighs these probabilistic ML scores against the hard metadata to
          classify the image into three evidence-based tiers: Authentic, Likely
          AI-Generated, or Inconclusive. To ensure explainability, an integrated
          Grad-CAM engine projects visual heatmaps directly over the spatial
          branch to highlight the exact regions driving the classification.
        </p>
      </div>

      <div id="contact" className="container mx-auto">
        <h2 className="text-2xl sm:text-3xl font-bold text-white mt-8">
          Contact Us
        </h2>
        {/* Isme function naam or variable naam se AI flag ho rha h for fucks sake */}
        <form onSubmit={formSubmitSambhalo}>
          <div className="flex w-full max-w-3xl border border-gray-400 rounded-3xl bg-gray-800 p-5 flex-col space-y-4 mt-4">
            <input
              type="text"
              name="name"
              placeholder="Name"
              required
              className="p-2 rounded-xl bg-gray-800 text-white border border-gray-600 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <input
              type="email"
              name="email"
              placeholder="Email"
              required
              className="p-2 rounded-xl bg-gray-800 text-white border border-gray-600 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <textarea
              name="message"
              placeholder="Message"
              required
              className="p-2 rounded-xl bg-gray-800 text-white border border-gray-600 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <button
              type="submit"
              disabled={submitHoRhaH}
              className="px-4 py-2 bg-blue-500 text-white rounded-xl hover:bg-blue-700 hover:cursor-pointer transition-colors duration-300 disabled:opacity-60"
            >
              {submitHoRhaH ? "Sending..." : "Send Message"}
            </button>
            {statusMsg && (
              <p aria-live="polite" className="text-sm text-gray-300">
                {statusMsg}
              </p>
            )}
          </div>
        </form>
      </div>
    </main>
  );
}
