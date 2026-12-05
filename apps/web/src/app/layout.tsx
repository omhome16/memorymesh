import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "MemoryMesh | Epistemic Control Plane Workbench",
  description:
    "Conflict-Aware Bi-Temporal Epistemic Memory Engine with JTMS Dependency Cascades, Subjective Logic, and Cryptographic Provenance.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#070b12] text-slate-100 antialiased selection:bg-cyan-500/30 selection:text-cyan-100">
        {children}
      </body>
    </html>
  );
}
