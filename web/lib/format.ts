export function timeAgo(iso: string): string {
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 30) return "vừa xong";
  if (s < 3600) return `${Math.floor(s / 60) || 1} phút trước`;
  if (s < 86400) return `${Math.floor(s / 3600)} giờ trước`;
  return `${Math.floor(s / 86400)} ngày trước`;
}

export function shortModel(v: string): string {
  return v.replace(/-\d{8}-\d{6}$/, "");
}

export function initials(name: string): string {
  // Chỉ lấy chữ cái/số (bỏ emoji, ký hiệu) để không cắt đôi ký tự Unicode.
  const words = name.trim().split(/\s+/).map((w) => Array.from(w).filter((ch) => /[\p{L}\p{N}]/u.test(ch)).join("")).filter(Boolean);
  if (!words.length) return "?";
  const first = Array.from(words[0])[0];
  const second = words.length > 1 ? Array.from(words[words.length - 1])[0] : Array.from(words[0])[1] ?? "";
  return (first + second).toUpperCase();
}
