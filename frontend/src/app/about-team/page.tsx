"use client";

import { motion, type Variants } from "framer-motion";
import { useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";

const teamMembers = [
  {
    name: "Yashowardhan Singh",
    role: "Lead Developer",
    image: "../images/funny_monkey.jpg",
    description:
      "Architecting the core AI pipeline and full-stack infrastructure.",
    socials: {
      portfolio: "/about-team",
      linkedin: "https://www.linkedin.com/in/yashowardhansw/",
    },
    gradient: "from-emerald-400 to-green-500",
    accent: "#10b981",
  },
  {
    name: "Sanchit Pawa",
    role: "Marketing Manager",
    image: "../images/sanchit.jpeg",
    description: "Driving growth strategies and building the TruthLens brand.",
    socials: {
      portfolio: "/about-team",
      linkedin: "https://www.linkedin.com/in/sanchit-pawa/",
    },
    gradient: "from-sky-400 to-blue-500",
    accent: "#38bdf8",
  },
  {
    name: "Kritarth Awasthi",
    role: "UI/UX Designer",
    image: "../images/funny_monkey.jpg",
    description: "Crafting beautiful, intuitive experiences that users love.",
    socials: {
      portfolio: "/about-team",
      linkedin: "https://www.linkedin.com/in/kritarth-awasthi18/",
    },
    gradient: "from-orange-400 to-amber-500",
    accent: "#f97316",
  },
];

const containerVariants: Variants = {
  hidden: {},
  visible: {
    transition: {
      staggerChildren: 0.18,
    },
  },
};

const cardVariants: Variants = {
  hidden: { opacity: 0, y: 60, scale: 0.94 },
  visible: {
    opacity: 1,
    y: 0,
    scale: 1,
    transition: { duration: 0.65, ease: [0.22, 1, 0.36, 1] },
  },
};

const titleVariants: Variants = {
  hidden: { opacity: 0, y: -30 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.7, ease: "easeOut" } },
};

const subtitleVariants: Variants = {
  hidden: { opacity: 0, y: -15 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.7, delay: 0.15, ease: "easeOut" } },
};

function GlobeIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="10" />
      <line x1="2" y1="12" x2="22" y2="12" />
      <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z" />
    </svg>
  );
}

function LinkedinIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
      <path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433a2.062 2.062 0 0 1-2.063-2.065 2.064 2.064 0 1 1 2.063 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z" />
    </svg>
  );
}

function TeamCard({
  member,
  index,
}: {
  member: (typeof teamMembers)[0];
  index: number;
}) {
  const router = useRouter();
  const [hovered, setHovered] = useState(false);
  const [mousePos, setMousePos] = useState({ x: 0, y: 0 });

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width - 0.5) * 18;
    const y = -((e.clientY - rect.top) / rect.height - 0.5) * 18;
    setMousePos({ x, y });
  };

  const handleMouseLeave = () => {
    setHovered(false);
    setMousePos({ x: 0, y: 0 });
  };

  return (
    <motion.div
      variants={cardVariants}
      className="relative group"
      onMouseMove={handleMouseMove}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={handleMouseLeave}
      style={{ perspective: "1000px" }}
    >
      <motion.div
        animate={{
          rotateX: mousePos.y,
          rotateY: mousePos.x,
          scale: hovered ? 1.04 : 1,
        }}
        transition={{ type: "spring", stiffness: 300, damping: 25 }}
        className="relative rounded-2xl overflow-hidden cursor-pointer"
        onClick={() => router.push(member.socials.portfolio)}
        style={{
          background: "rgba(15, 15, 25, 0.8)",
          border: "1px solid rgba(255,255,255,0.08)",
          boxShadow: hovered
            ? `0 25px 60px -10px ${member.accent}55, 0 0 0 1px ${member.accent}33`
            : "0 8px 32px rgba(0,0,0,0.4)",
          backdropFilter: "blur(12px)",
        }}
      >
        {/* Glow overlay on hover */}
        <div
          className={`absolute inset-0 bg-gradient-to-br ${member.gradient} transition-opacity duration-500 pointer-events-none`}
          style={{ opacity: hovered ? 0.12 : 0 }}
        />

        {/* Image */}
        <div className="relative overflow-hidden" style={{ height: "280px" }}>
          <motion.img
            src={member.image}
            alt={member.name}
            className="w-full h-full object-cover object-top"
            animate={{ scale: hovered ? 1.08 : 1 }}
            transition={{ duration: 0.5, ease: "easeOut" }}
          />
          <div className="absolute inset-0 bg-gradient-to-t from-[#0a0a14] via-transparent to-transparent pointer-events-none" />
          <motion.div
            className={`absolute top-0 left-0 right-0 h-1 bg-gradient-to-r ${member.gradient} pointer-events-none`}
            animate={{ scaleX: hovered ? 1 : 0.3, opacity: hovered ? 1 : 0.6 }}
            style={{ transformOrigin: "left" }}
            transition={{ duration: 0.4 }}
          />
          {/* Card number badge */}
          <div
            className="absolute top-4 right-4 w-8 h-8 rounded-full flex items-center justify-center text-xs font-bold text-white pointer-events-none"
            style={{
              background: "rgba(255,255,255,0.12)",
              backdropFilter: "blur(8px)",
              border: "1px solid rgba(255,255,255,0.2)",
            }}
          >
            0{index + 1}
          </div>
          {/* LinkedIn badge — separate clickable element */}
          <a
            href={member.socials.linkedin}
            target="_blank"
            rel="noopener noreferrer"
            onClick={(e) => e.stopPropagation()}
            className="absolute top-4 left-4 flex items-center gap-1 text-xs font-medium px-2 py-1 rounded-md"
            style={{
              background: "rgba(10,102,194,0.75)",
              color: "#fff",
              backdropFilter: "blur(6px)",
              border: "1px solid rgba(255,255,255,0.15)",
            }}
          >
            <LinkedinIcon />
          </a>
        </div>

        {/* Content */}
        <div className="p-6">
          <div
            className={`inline-block px-3 py-1 rounded-full text-xs font-semibold mb-3 bg-gradient-to-r ${member.gradient}`}
            style={{ opacity: hovered ? 1 : 0.75 }}
          >
            {member.role}
          </div>
          <h2 className="text-xl font-bold text-white leading-tight mb-2">
            {member.name}
          </h2>
          <p className="text-sm leading-relaxed" style={{ color: "rgba(200,200,220,0.7)" }}>
            {member.description}
          </p>

          {/* Visit hint */}
          <Link href={member.socials.portfolio} target="_blank" rel="noopener noreferrer" onClick={(e) => e.stopPropagation()}>
          <motion.div
            className="flex items-center gap-1.5 mt-5 text-xs font-medium pointer-events-none"
            animate={{ opacity: hovered ? 1 : 0.35, x: hovered ? 0 : -4 }}
            transition={{ duration: 0.3 }}
            style={{ color: member.accent }}
          >
            Visit Portfolio ↗
          </motion.div>
            </Link>
        </div>
      </motion.div>
    </motion.div>
  );
}

export default function AboutTeam() {
  return (
    <main
      className="min-h-screen w-full flex flex-col items-center px-6 py-16"
      style={{ background: "#000000" }}
    >

      {/* Header */}
      <div className="text-center mb-16 relative z-10">
        

        <motion.h1
          variants={titleVariants}
          initial="hidden"
          animate="visible"
          className="text-5xl md:text-6xl font-extrabold text-white tracking-tight"
        >
          Meet Our Team
        </motion.h1>

        <motion.p
          variants={subtitleVariants}
          initial="hidden"
          animate="visible"
          className="mt-4 text-lg max-w-xl mx-auto"
          style={{ color: "rgba(180,180,180,0.7)" }}
        >
          A passionate crew building the future of media authenticity, one pixel at a time.
        </motion.p>
      </div>

      {/* Cards Grid */}
      <motion.div
        className="grid grid-cols-1 md:grid-cols-3 gap-7 w-full max-w-5xl relative z-10"
        variants={containerVariants}
        initial="hidden"
        animate="visible"
      >
        {teamMembers.map((member, i) => (
          <TeamCard key={member.name} member={member} index={i} />
        ))}
      </motion.div>
    </main>
  );
}
