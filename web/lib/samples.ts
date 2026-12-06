/** Bình luận mẫu để demo khi chưa có khán giả + bộ sinh teencode (mô phỏng trôi dữ liệu). */

export const SAMPLE_COMMENTS: string[] = [
  "Bài review chi tiết quá, cảm ơn bạn đã chia sẻ",
  "Mình thấy căng tin trong trường giá vẫn ổn, chỉ là hơi đông thôi",
  "Năm nhất mình cũng ở ký túc xá, vui lắm, quen được nhiều bạn",
  "Giải tích 1 chăm làm bài tập tuần là qua được nhé các bạn",
  "Có ai biết quán bún chả nào ngon gần cổng Parabol không?",
  "Thầy cô dạy nhiệt tình, chỉ cần mình chịu khó hỏi bài",
  "Hôm nào rảnh mình cũng phải thử quán cơm rang bạn nói mới được",
  "Đồng ý với bạn, mùa hè ở ký túc xá đúng là nóng thật",
  "Mình học lại môn này rồi, lần hai thấy dễ hiểu hơn nhiều",
  "Bài viết hữu ích cho tân sinh viên, mong bạn viết thêm",
  "Đồ ăn ở đây dở vãi, ăn một lần là chừa",
  "Môn gì mà khó vãi cả chưởng, học mãi không vào",
  "Đm thi xong môn này muốn khóc luôn",
  "Giá thì đắt vl mà phần ăn bé tí",
  "Ở ký túc xá ồn ào vãi, đêm không ngủ được",
  "Cái đề thi gì mà như cc, chả ai làm được",
  "Thằng viết bài này ngu như bò, biết gì mà review",
  "Bọn bán hàng ở đây toàn lũ lừa đảo, cút hết đi",
  "Đứa nào chê ký túc xá thì cút về nhà mà ở, đồ mất dạy",
  "Loại người như mày không đáng học Bách Khoa",
];

const WORD_MAP: Record<string, string[]> = {
  không: ["ko", "k", "khum", "hông"],
  được: ["dc", "đc"],
  vậy: ["z", "v"],
  biết: ["bít", "bik"],
  gì: ["j"],
  anh: ["a"],
  em: ["e"],
  yêu: ["iu"],
  quá: ["wá", "qá"],
  rồi: ["r", "rùi"],
  thôi: ["thui"],
  với: ["vs"],
  người: ["ng"],
  mình: ["mk", "mik"],
  bạn: ["bn", "b"],
  luôn: ["lun"],
  cũng: ["cx"],
  thích: ["thik"],
  chưa: ["chx"],
  muốn: ["mún"],
  nhiều: ["nhìu"],
  lắm: ["lém"],
  vui: ["zui"],
  và: ["vs"],
};

function removeDiacritics(s: string): string {
  return s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/đ/g, "d").replace(/Đ/g, "D");
}

const CHAR_RULES: [string, string][] = [["ph", "f"], ["qu", "w"], ["gi", "j"], ["c", "k"], ["y", "i"]];

/** Biến đổi mỗi từ với xác suất `prob` (thay từ teencode, đổi phụ âm, bỏ dấu). */
export function teencodify(text: string, prob = 0.8): string {
  const out = text.split(/(\s+)/).map((tok) => {
    if (!tok.trim() || Math.random() >= prob) return tok;
    const low = tok.toLowerCase();
    if (WORD_MAP[low]) return WORD_MAP[low][Math.floor(Math.random() * WORD_MAP[low].length)];
    if (Math.random() < 0.5) {
      const rule = CHAR_RULES.find(([a]) => low.includes(a));
      if (rule) return low.replace(rule[0], rule[1]);
    }
    return removeDiacritics(tok);
  });
  let s = out.join("");
  if (Math.random() < prob * 0.3) s += s.slice(-1).repeat(2 + Math.floor(Math.random() * 3));
  return s;
}

export function pick<T>(xs: T[]): T {
  return xs[Math.floor(Math.random() * xs.length)];
}
