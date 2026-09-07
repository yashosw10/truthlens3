import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import Navbar from "../components/navAndfoot/navbar";
import Footer from "../components/navAndfoot/footer";

const geistSans = Geist({
    variable: "--font-geist-sans",
    subsets: ["latin"],
});

const geistMono = Geist_Mono({
    variable: "--font-geist-mono",
    subsets: ["latin"],
});

export const metadata: Metadata = {
    title: "TruthLense",
    description: "Truthlense is a multimodal AI image authenticity analyzer that uses advanced machine learning algorithms to detect manipulated or fake images. It provides users with a reliable tool to verify the authenticity of images and combat misinformation.",
};

// needed so mobile browsers don't zoom out and ignore our breakpoints
export const viewport = {
    width: "device-width",
    initialScale: 1,
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
    return (
        <html
            lang="en"
            className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
        >
            <body id="home" className="flex min-h-screen flex-col bg-white">
                <Navbar />
                {children}
                <Footer />
            </body>
        </html>
    );
}