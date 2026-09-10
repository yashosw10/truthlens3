"use client";

import { type FormEvent, useState } from "react";
import { motion, type Variants } from "framer-motion";
import ImageUpload from "../components/upload/ImageUpload";

// ── animation variants ──────────────────────────────────────────────────────

const fadeUp: Variants = {
  hidden: { opacity: 0, y: 40 },
  visible: (delay = 0) => ({
    opacity: 1,
    y: 0,
    transition: { duration: 0.65, ease: [0.22, 1, 0.36, 1], delay },
  }),
};

const fadeRight: Variants = {
  hidden: { opacity: 0, x: 40 },
  visible: {
    opacity: 1,
    x: 0,
    transition: { duration: 0.7, ease: [0.22, 1, 0.36, 1], delay: 0.2 },
  },
};

const stagger: Variants = {
  hidden: {},
  visible: { transition: { staggerChildren: 0.1, delayChildren: 0.15 } },
};

const fieldVariant: Variants = {
  hidden: { opacity: 0, y: 18 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.45, ease: "easeOut" } },
};

// ── component ────────────────────────────────────────────────────────────────

export default function Home() {
  const [submitHoRhaH, setsubmitHoRhaH] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");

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
      {/* ── Hero section ── */}
      <div className="container mx-auto mb-8 flex flex-col md:flex-row md:h-[calc(100vh-6.5rem)] gap-6">
        <div className="mb-4 md:mb-8 md:w-md shrink-0">
          <motion.h1
            variants={fadeUp}
            custom={0}
            initial="hidden"
            animate="visible"
            className="text-5xl sm:text-6xl text-white font-extrabold"
          >
            TruthLens
          </motion.h1>
          <motion.p
            variants={fadeUp}
            custom={0.15}
            initial="hidden"
            animate="visible"
            className="text-lg sm:text-xl text-gray-300 mt-4"
          >
            Multimodal AI Image Authenticity Analyzer
          </motion.p>
        </div>

        {/* Image upload section */}
        <ImageUpload />
      </div>

      {/* ── About section ── */}
      <motion.div
        id="about"
        className="container mx-auto"
        variants={fadeUp}
        custom={0}
        initial="hidden"
        whileInView="visible"
        viewport={{ once: true, amount: 0.2 }}
      >
        <h2 className="text-2xl sm:text-3xl font-bold text-white">
          About TruthLens
        </h2>
        {/* Ye paragraph AI flag ho sakta h */}
        <p className="text-md text-gray-300 mt-4 text-justify">
          <b>TruthLens</b> is an advanced digital image forensics platform
          designed to combat the proliferation of photorealistic, AI-generated
          images. Instead of relying on fragile binary &ldquo;Real or Fake&rdquo;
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
      </motion.div>

      {/* ── Contact section ── */}
      <motion.div
        id="contact"
        className="container mx-auto"
        variants={fadeUp}
        custom={0}
        initial="hidden"
        whileInView="visible"
        viewport={{ once: true, amount: 0.2 }}
      >
        <h2 className="text-2xl sm:text-3xl font-bold text-white mt-8">
          Contact Us
        </h2>
        {/* Isme function naam or variable naam se AI flag ho rha h for fucks sake */}
        <form onSubmit={formSubmitSambhalo}>
          <motion.div
            className="flex w-full max-w-3xl border border-gray-400 rounded-3xl bg-gray-800 p-5 flex-col space-y-4 mt-4"
            variants={stagger}
            initial="hidden"
            whileInView="visible"
            viewport={{ once: true, amount: 0.3 }}
          >
            <motion.input
              variants={fieldVariant}
              type="text"
              name="name"
              placeholder="Name"
              required
              className="p-2 rounded-xl bg-gray-800 text-white border border-gray-600 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <motion.input
              variants={fieldVariant}
              type="email"
              name="email"
              placeholder="Email"
              required
              className="p-2 rounded-xl bg-gray-800 text-white border border-gray-600 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <motion.textarea
              variants={fieldVariant}
              name="message"
              placeholder="Message"
              required
              className="p-2 rounded-xl bg-gray-800 text-white border border-gray-600 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <motion.button
              variants={fieldVariant}
              type="submit"
              disabled={submitHoRhaH}
              whileHover={{ scale: 1.02 }}
              whileTap={{ scale: 0.97 }}
              className="px-4 py-2 bg-blue-500 text-white rounded-xl hover:bg-blue-700 hover:cursor-pointer transition-colors duration-300 disabled:opacity-60"
            >
              {submitHoRhaH ? "Sending..." : "Send Message"}
            </motion.button>
            {statusMsg && (
              <motion.p
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                aria-live="polite"
                className="text-sm text-gray-300"
              >
                {statusMsg}
              </motion.p>
            )}
          </motion.div>
        </form>
      </motion.div>
    </main>
  );
}
