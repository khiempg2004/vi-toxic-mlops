import "server-only";

import fs from "node:fs";
import path from "node:path";

import Database from "better-sqlite3";

import type { Comment, Label } from "./types";

const DB_PATH = process.env.DB_PATH ?? path.join(process.cwd(), "data", "bkreview.db");

const SCHEMA = `
CREATE TABLE IF NOT EXISTS posts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  body TEXT NOT NULL,
  author TEXT NOT NULL,
  emoji TEXT NOT NULL DEFAULT '📝',
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS comments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
  author TEXT NOT NULL,
  text TEXT NOT NULL,
  label TEXT NOT NULL,
  model_version TEXT NOT NULL,
  source TEXT NOT NULL,
  latency_ms REAL NOT NULL,
  reported TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id, id);
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  comment_id INTEGER NOT NULL REFERENCES comments(id) ON DELETE CASCADE,
  predicted TEXT NOT NULL,
  corrected TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
`;

const SEED_POSTS = [
  {
    emoji: "🍜",
    title: "Review căng tin & quán ăn quanh Bách Khoa: chỗ nào ngon - bổ - rẻ?",
    body:
      "Sau 3 năm ăn uống quanh trường, mình tổng hợp lại vài chỗ quen: căng tin trong trường giá ổn nhưng giờ trưa rất đông, " +
      "dãy quán phía cổng Trần Đại Nghĩa nhiều lựa chọn hơn, cơm rang và bún chả là 2 món được gọi nhiều nhất. " +
      "Các bạn hay ăn ở đâu? Chỗ nào nên thử, chỗ nào nên tránh?",
  },
  {
    emoji: "📐",
    title: "Review môn Giải tích 1: có thật là 'môn trượt quốc dân'?",
    body:
      "Môn đầu tiên mà gần như ai vào Bách Khoa cũng phải học. Khối lượng bài tập nhiều, đề thi cuối kỳ không dễ, " +
      "nhưng nếu làm đều bài tập tuần và ôn lại giới hạn, đạo hàm, tích phân thì qua môn không quá khó. " +
      "Kinh nghiệm học của các bạn thế nào?",
  },
  {
    emoji: "🏠",
    title: "Review ký túc xá Bách Khoa: có đáng ở không?",
    body:
      "Ưu điểm: gần giảng đường, chi phí thấp, dễ kết bạn. Nhược điểm: phòng đông người, giờ giấc có quy định, " +
      "mùa hè khá nóng. Với tân sinh viên ở tỉnh thì mình nghĩ năm nhất nên thử ở KTX. Các bạn thấy sao?",
  },
];

type GlobalWithDb = typeof globalThis & { __bkreviewDb?: Database.Database };

export function getDb(): Database.Database {
  const g = globalThis as GlobalWithDb;
  if (g.__bkreviewDb) return g.__bkreviewDb;
  fs.mkdirSync(path.dirname(DB_PATH), { recursive: true });
  const db = new Database(DB_PATH);
  db.pragma("journal_mode = WAL");
  db.pragma("foreign_keys = ON");
  db.exec(SCHEMA);
  const { n } = db.prepare("SELECT COUNT(*) AS n FROM posts").get() as { n: number };
  if (n === 0) {
    const ins = db.prepare("INSERT INTO posts (title, body, author, emoji) VALUES (?, ?, ?, ?)");
    for (const p of SEED_POSTS) ins.run(p.title, p.body, "BK Review", p.emoji);
  }
  g.__bkreviewDb = db;
  return db;
}

/** Ẩn nội dung bình luận HATE khỏi API công khai. */
export function sanitize(c: Comment): Comment {
  return c.label === "HATE" ? { ...c, text: "", hidden: true } : c;
}

export function insertComment(row: {
  post_id: number;
  author: string;
  text: string;
  label: Label;
  model_version: string;
  source: string;
  latency_ms: number;
}): Comment {
  const db = getDb();
  const info = db
    .prepare(
      `INSERT INTO comments (post_id, author, text, label, model_version, source, latency_ms)
       VALUES (@post_id, @author, @text, @label, @model_version, @source, @latency_ms)`,
    )
    .run(row);
  return db.prepare("SELECT * FROM comments WHERE id = ?").get(info.lastInsertRowid) as Comment;
}
