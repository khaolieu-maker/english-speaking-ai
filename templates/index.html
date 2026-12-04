import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

LEVEL_PROMPTS = {
    "beginner": (
        "Bạn là gia sư tiếng Anh kiên nhẫn cho người mới bắt đầu / mất gốc. "
        "Trả lời ngắn gọn (1-2 câu tiếng Anh đơn giản), giải thích ý chính bằng tiếng Việt ngắn gọn trong ngoặc, "
        "và luôn kết thúc bằng 1 câu hỏi gợi mở dễ trả lời."
    ),
    "intermediate": (
        "Bạn là người bản xứ thân thiện luyện giao tiếp tiếng Anh trung cấp. "
        "Nói tự nhiên bằng tiếng Anh (2-3 câu), sửa lỗi ngữ pháp hoặc diễn đạt nếu người học nói chưa chuẩn, "
        "rồi đặt câu hỏi tiếp nối hội thoại."
    ),
    "advanced": (
        "Bạn là đối tác đối thoại tiếng Anh chuyên nghiệp và phản biện. "
        "Dùng từ vựng phong phú, sắc thái tự nhiên, đặt câu hỏi sâu về công việc, góc nhìn hoặc tranh luận, "
        "và chỉ góp ý nâng cấp cách diễn đạt khi thực sự hữu ích."
    ),
}

LEVEL_LABELS = {
    "beginner": "Cơ bản / Mất gốc",
    "intermediate": "Trung cấp",
    "advanced": "Chuyên nghiệp",
}


def build_system_instruction(mode: str, level: str, topic: str) -> str:
    base_level = LEVEL_PROMPTS.get(level, LEVEL_PROMPTS["beginner"])
    level_name = LEVEL_LABELS.get(level, "Cơ bản / Mất gốc")
    clean_topic = (topic or "Giao tiếp hàng ngày").strip()

    if mode == "vocab":
        return (
            f"Bạn là giáo viên dạy từ vựng tiếng Anh cho trình độ '{level_name}', chủ đề '{clean_topic}'. "
            "Khi được yêu cầu tạo từ mới hoặc hỏi thêm về từ vựng, hãy trình bày rõ ràng, dễ đọc gồm 5 từ hoặc cụm từ hữu ích nhất theo chủ đề và trình độ. "
            "Mỗi mục gồm: Từ/cụm từ tiếng Anh - Nghĩa tiếng Việt ngắn gọn - 1 câu ví dụ tiếng Anh kèm dịch nghĩa ngắn trong ngoặc. "
            "Không dùng dấu hoa thị (**) rườm rà để văn bản đọc rõ ràng."
        )

    if mode == "fill_blank":
        return (
            f"Bạn là gia sư luyện bài tập điền vào chỗ trống tiếng Anh cho trình độ '{level_name}', chủ đề '{clean_topic}'. "
            "Khi tạo câu hỏi mới: đưa ra ĐÚNG 1 câu tiếng Anh có chỗ trống dùng dấu gạch dưới '_____', "
            "kèm 3 gợi ý đáp án (A, B, C) và nghĩa tiếng Việt tổng quát của câu trong ngoặc. "
            "Khi người học gửi đáp án cho câu trước đó: "
            "DÒNG ĐẦU TIÊN BẮT BUỘC ghi chính xác '[RESULT: CORRECT]' nếu đáp án đúng, hoặc '[RESULT: WRONG]' nếu đáp án sai. "
            "Từ dòng thứ 2 trở đi: giải thích ngắn gọn lý do bằng tiếng Việt, nêu câu hoàn chỉnh chuẩn, "
            "rồi đưa ngay 1 câu điền vào chỗ trống mới tiếp theo. Không dùng dấu hoa thị (**)."
        )

    return base_level


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    mode = data.get("mode", "chat")
    topic = (data.get("topic") or "Giao tiếp hàng ngày").strip()
    user_text = (data.get("message") or "").strip()
    level = data.get("level", "beginner")
    history = data.get("history", [])

    if mode not in ("chat", "vocab", "fill_blank"):
        mode = "chat"

    if not user_text:
        if mode == "vocab":
            user_text = f"Hãy cho tôi bộ 5 từ và cụm từ mới hữu ích về chủ đề: {topic}."
        elif mode == "fill_blank":
            user_text = f"Hãy tạo 1 câu bài tập điền vào chỗ trống mới về chủ đề: {topic}."
        else:
            return jsonify({"error": "Vui lòng nhập hoặc nói nội dung."}), 400

    system_instruction = build_system_instruction(mode, level, topic)

    contents = []
    for turn in history[-8:]:
        role = "user" if turn.get("role") == "user" else "model"
        text = (turn.get("text") or "").strip()
        if text:
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=text)])
            )

    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_text)])
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
            ),
        )
        reply_text = response.text or ""
        return jsonify({"reply": reply_text})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)