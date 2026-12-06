"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV = [
  { href: "/", label: "Bảng tin" },
  { href: "/admin", label: "Admin · MLOps" },
];

export default function Header() {
  const path = usePathname();
  return (
    <header className="sticky top-0 z-20 border-b border-black/10 bg-white">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4">
        <Link href="/" className="flex items-center gap-2">
          <span className="grid h-9 w-9 place-items-center rounded-lg bg-[#b4121b] text-sm font-bold text-white">BK</span>
          <span className="text-lg font-semibold">
            BK Review <span className="hidden text-sm font-normal text-[var(--muted)] sm:inline">· bình luận được AI kiểm duyệt</span>
          </span>
        </Link>
        <nav className="flex gap-1">
          {NAV.map((n) => {
            const active = n.href === "/" ? path === "/" : path.startsWith(n.href);
            return (
              <Link
                key={n.href}
                href={n.href}
                className={`rounded-lg px-3 py-2 text-sm font-medium ${active ? "bg-[#e7f0ff] text-[#1659c7]" : "text-[var(--muted)] hover:bg-black/5"}`}
              >
                {n.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
