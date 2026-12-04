import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VeriHire RAG — AI Resume & JD Analyzer with Evaluation Harness",
  description:
    "Production-grade, 100% free-to-host RAG application combining pgvector + BM25 Reciprocal Rank Fusion, strict grounded [Chunk ID] citations, and an automated LLM evaluation lab.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased selection:bg-indigo-500/30 selection:text-indigo-200">
        {children}
      </body>
    </html>
  );
}
