import type { Metadata, Viewport } from "next";
import { Archivo, Martian_Mono } from "next/font/google";
import "./globals.css";

// Archivo for prose and the big question, Martian Mono for labels, tool names,
// paths and code. Both carry a width axis: the wordmark runs Archivo expanded,
// code runs Martian Mono narrow so long paths fit.
const sans = Archivo({ variable: "--font-sans", subsets: ["latin"], axes: ["wdth"] });
const mono = Martian_Mono({ variable: "--font-mono", subsets: ["latin"], axes: ["wdth"] });

export const metadata: Metadata = {
  title: "Repo Q&A Agent",
  description: "Ask questions about any GitHub repo, answered from its source with citations",
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#e7e4dc" },
    { media: "(prefers-color-scheme: dark)", color: "#0a0a09" },
  ],
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`} suppressHydrationWarning>
      <head>
        {/* Apply a saved theme before first paint so the page does not flash. */}
        <script
          dangerouslySetInnerHTML={{
            __html: `try{var t=localStorage.getItem("theme");if(t)document.documentElement.dataset.theme=t}catch(e){}`,
          }}
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
