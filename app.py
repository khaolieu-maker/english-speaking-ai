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


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_text = (data.get("message") or "").strip()
    level = data.get("level", "beginner")
    history = data.get("history", [])

    if not user_text:
        return jsonify({"error": "Vui lòng nhập hoặc nói nội dung."}), 400

    system_instruction = LEVEL_PROMPTS.get(level, LEVEL_PROMPTS["beginner"])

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