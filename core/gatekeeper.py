from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from config.settings import PROJECT_ROOT, get_role_config
from core.llm_client import OllamaClient

_IS_WINDOWS = sys.platform == "win32"
_OS_LABEL = "Windows" if _IS_WINDOWS else "Ubuntu Linux"

CREW_LABELS: dict[int, str] = {
    1: f"Tổ 1 — SysAdmin (Hệ thống {_OS_LABEL})",
    2: "Tổ 2 — Dev (Lập trình & Kiểm thử)",
    3: "Tổ 3 — Research (Tìm kiếm & Dữ liệu)",
    4: "Tổ 4 — Study (Học tập & Slide)",
}

VALID_DIRECT_AGENTS = {"sysadmin", "dev", "research", "study"}

LEGACY_AGENT_ALIASES: dict[str, str] = {
    "1A": "sysadmin",
    "1B": "sysadmin",
    "2A": "dev",
    "2B": "dev",
    "2C": "dev",
    "3A": "research",
    "3B": "research",
    "3C": "research",
    "4A": "study",
    "4B": "study",
}

AGENT_TO_CREW: dict[str, int] = {
    "sysadmin": 1,
    "dev": 2,
    "research": 3,
    "study": 4,
}

CREW_TO_AGENT: dict[int, str] = {v: k for k, v in AGENT_TO_CREW.items()}

# Ngưỡng thực nghiệm đã hiệu chỉnh theo hình học không gian vector của model intfloat/multilingual-e5-small
# (E5 có vùng cosine nền 0.84-0.87 cho câu cùng ngôn ngữ, nên ngưỡng 0.880 + margin 0.018 tách rõ câu rõ ý và câu mơ hồ)
SEMANTIC_MIN_SCORE = 0.880
SEMANTIC_MIN_MARGIN = 0.018

# Câu mẫu đại diện cho 5 nhóm định tuyến (nhúng 1 lần bằng model E5 CPU sẵn có, 0 VRAM)
ROUTE_PROTOTYPES: dict[str, list[str]] = {
    "chat": [
        "Xin chào, hôm nay bạn khỏe không?",
        "Giải thích ngắn gọn khái niệm và so sánh sự khác nhau giữa hai thuật ngữ",
        "Cho mình một ví dụ ngắn dễ hiểu khi đang học lập trình cơ bản",
        "Dịch đoạn văn tiếng Anh này sang tiếng Việt tự nhiên",
        "Tư vấn cho mình cách quản lý thời gian hiệu quả hơn",
        "Viết giúp mình một đoạn email xin nghỉ phép lịch sự",
        "Cảm ơn bạn rất nhiều nhé",
    ],
    "sysadmin": (
        [
            "Mở phần mềm Notepad, Chrome hoặc VS Code trên máy Windows",
            "Mở trình duyệt Edge truy cập trang chủ YouTube",
            "Kiểm tra thông tin cấu hình hệ thống Windows hiện tại trên máy tính",
            "Tìm đường dẫn hoặc ứng dụng đã cài đặt trên Windows bằng find_windows_app",
            "Cài đặt phần mềm bằng winget trên Windows",
            "Chạy lệnh PowerShell kiểm tra danh sách tiến trình và dung lượng ổ cứng",
        ]
        if _IS_WINDOWS
        else [
            "Mở phần mềm Firefox, Chrome hoặc VS Code trên máy Ubuntu Linux",
            "Mở trình duyệt truy cập trang chủ YouTube",
            "Kiểm tra thông tin cấu hình hệ thống Ubuntu Linux hiện tại trên máy tính",
            "Tìm đường dẫn hoặc launcher ứng dụng đã cài đặt trên máy Ubuntu Linux",
            "Cài đặt phần mềm bằng apt, snap hoặc flatpak trên Ubuntu",
            "Chạy lệnh Bash kiểm tra danh sách tiến trình và dung lượng ổ cứng",
        ]
    ),
    "dev": [
        "Viết script Python lưu vào sandbox và chạy kiểm tra in kết quả",
        "Viết hàm Python lưu thành tệp .py trong sandbox rồi tự chạy thử",
        "Debug và sửa lỗi mã nguồn Python đang bị fail unit test pytest",
        "Xây dựng ứng dụng bot tự động bằng Python và kiểm thử trong hộp cát",
        "Tối ưu hóa đoạn code Python đọc ghi tệp JSON trong sandbox",
    ],
    "research": [
        "Tra cứu nhanh trên web thông tin mới nhất và nêu nguồn tham khảo",
        "Tra cứu trên web xem phiên bản mới nhất của phần mềm hoặc ngôn ngữ lập trình",
        "Tìm kiếm trên internet về giá vàng, thời tiết hoặc tin tức thời sự hôm nay",
        "Tìm thông tin tài liệu kỹ thuật API, tham số cấu hình và thư viện trên mạng",
        "Tóm tắt nội dung video YouTube hoặc bài viết từ đường link URL",
        "Phân tích dữ liệu file CSV doanh thu và vẽ biểu đồ thống kê báo cáo",
    ],
    "study": [
        "Đọc giáo trình PDF và tóm tắt kiến thức cốt lõi để ôn thi",
        "Tạo bộ slide thuyết trình PowerPoint .pptx từ nội dung tài liệu",
        "Lập dàn ý học tập và xuất ghi chú Markdown vào sandbox",
        "Chuyển đổi tài liệu Markdown Marp thành file trình chiếu slide",
        "Soạn flashcard và câu hỏi ôn tập môn học từ tài liệu có sẵn",
    ],
}

_CHAIN_OR_COMPLEX_RE = re.compile(
    r"(rồi\s+(?:viết|tạo|xuất|làm|chạy|gửi|mở)|sau\s+đó\s+(?:viết|tạo|xuất|làm|chạy|gửi)|"
    r"kết\s+hợp\s+.*?\s+và|vừa\s+.*?\s+vừa|cào\s+.*?(?:bot|script|code)|"
    r"từ\s+web\s+.*?(?:slide|pptx|bot|code))",
    re.IGNORECASE | re.UNICODE,
)


class GatekeeperDecision(BaseModel):
    """Structured Output nhẹ ở hậu trường để phân luồng tự nhiên (kiến trúc 4 Agent đơn tinh gọn)."""

    is_clear: bool = Field(description="Yêu cầu đã đủ thông tin để trả lời hoặc thực thi chưa")
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1-2 câu hỏi tự nhiên, ngắn gọn nếu thật sự thiếu dữ liệu bắt buộc",
    )
    execution_mode: Literal["chat", "direct", "single_crew", "chain"] = Field(
        description=(
            "'chat': trò chuyện, hỏi đáp, tư vấn, dịch thuật, giải thích hoặc viết đoạn code ngắn không cần chạm file/hệ thống; "
            "'direct': 1 agent đơn thực thi nhanh (sysadmin, dev, research, study); "
            "'single_crew': tác vụ chuyên sâu cần toàn bộ luồng của 1 agent/tổ (như Dev kèm chạy pytest tự động); "
            "'chain': tác vụ lai nối tiếp nhiều agent khác nhau (VD: [3, 2])."
        )
    )
    target_crews: list[int] = Field(
        default_factory=list,
        description="Danh sách mã tổ (1=sysadmin, 2=dev, 3=research, 4=study) nếu execution_mode là single_crew hoặc chain",
    )
    direct_agent_id: str | None = Field(
        default=None,
        description="Mã agent ('sysadmin','dev','research','study') nếu execution_mode là 'direct'",
    )
    action_brief: str = Field(default="", description="Mô tả ngắn gọn 1 câu ý định của người dùng")
    planned_actions: list[str] = Field(default_factory=list)
    routed_by: str = Field(default="llm", description="Nguồn định tuyến: 'semantic_router' hoặc 'llm'")
    router_score: float | None = Field(default=None, exclude=True)
    router_margin: float | None = Field(default=None, exclude=True)

    @field_validator("clarifying_questions")
    @classmethod
    def limit_questions(cls, v: list[str]) -> list[str]:
        return [q.strip() for q in v if q.strip()][:3]

    @field_validator("target_crews")
    @classmethod
    def validate_crews(cls, v: list[int]) -> list[int]:
        for cid in v:
            if cid not in CREW_LABELS:
                raise ValueError(f"Mã tổ không hợp lệ: {cid}. Chỉ chấp nhận 1, 2, 3, 4.")
        return v

    @field_validator("direct_agent_id")
    @classmethod
    def validate_direct_agent(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        raw = v.strip()
        lowered = raw.lower()
        if lowered in VALID_DIRECT_AGENTS:
            return lowered
        upper = raw.upper()
        if upper in LEGACY_AGENT_ALIASES:
            return LEGACY_AGENT_ALIASES[upper]
        raise ValueError(f"Mã direct_agent_id không hợp lệ: {raw}")

    @model_validator(mode="after")
    def ensure_deterministic_consistency(self) -> "GatekeeperDecision":
        if not self.is_clear and not self.clarifying_questions:
            if self.planned_actions:
                self.clarifying_questions = [a.strip() for a in self.planned_actions if a.strip()][:2]
            if not self.clarifying_questions:
                self.clarifying_questions = [
                    "Bạn cho mình biết thêm tên file hoặc thông tin chi tiết cần xử lý nhé?"
                ]

        if self.execution_mode == "direct" and not self.direct_agent_id:
            cid = self.target_crews[0] if self.target_crews else 2
            self.direct_agent_id = CREW_TO_AGENT.get(cid, "dev")
        elif self.execution_mode in ("single_crew", "chain") and not self.target_crews:
            if self.direct_agent_id and self.direct_agent_id in AGENT_TO_CREW:
                self.target_crews = [AGENT_TO_CREW[self.direct_agent_id]]
            else:
                self.target_crews = [2]
        return self


GATEKEEPER_SYSTEM_PROMPT = f"""Bạn là bộ phân luồng ngầm thông minh của trợ lý AI cá nhân trên máy {_OS_LABEL} ({PROJECT_ROOT}).
Nhiệm vụ: hiểu tự nhiên ý người dùng (kể cả viết tắt, thiếu dấu, sai chính tả nhẹ như "outube" -> YouTube) và xuất JSON phân luồng sang 4 Agent đơn tinh gọn.

Danh sách 4 Agent đơn:
- "sysadmin" (Tổ 1): Mở phần mềm {_OS_LABEL}, mở trang web, kiểm tra cấu hình máy, chạy lệnh hệ thống.
- "dev" (Tổ 2): Viết/sửa/chạy mã nguồn Python, xây dựng bot, kiểm thử tự động pytest trong sandbox.
- "research" (Tổ 3): Tìm kiếm web thời sự/giá cả/tin tức, đọc/tóm tắt đường link URL & YouTube, phân tích CSV/Excel, viết báo cáo.
- "study" (Tổ 4): Đọc/tóm tắt tài liệu học tập, soạn ghi chú Markdown, xuất slide PowerPoint .pptx/.pdf.

Quy tắc chọn execution_mode:
1. "chat": Câu chào hỏi, trò chuyện đời thường, suy luận logic, tư vấn, dịch thuật, giải thích kiến thức nền tảng cố định (KHÔNG cần thông tin thời sự/web mới và KHÔNG chạm vào file/ứng dụng trên máy).
2. "direct": Tác vụ gọn xử lý trong 1 Agent đơn (`direct_agent_id` là `"sysadmin"`, `"dev"`, `"research"`, hoặc `"study"`):
   - Mở app/web, kiểm tra cấu hình máy -> `direct_agent_id="sysadmin"`
   - Tìm web, đọc/tóm tắt URL/YouTube, phân tích dữ liệu -> `direct_agent_id="research"`
   - Tạo/chạy 1 script Python đơn giản -> `direct_agent_id="dev"`
   - Đọc/tóm tắt tài liệu, ghi chú Markdown, làm slide -> `direct_agent_id="study"`
3. "single_crew": Tác vụ chuyên sâu cần quy trình đầy đủ của 1 tổ (đặc biệt `[2]` Dev kèm vòng chạy pytest tự động, hoặc `[3]` nghiên cứu sâu + báo cáo, `[4]` giáo trình + slide).
4. "chain": Tác vụ lai nối tiếp nhiều tổ khác nhau (VD: `[3, 2]` cào dữ liệu rồi viết bot).

Nguyên tắc tự nhiên & đọc hiểu lỗi gõ phím tiếng Việt (Telex / QWERTY):
- "to,s tắt", "to.s tắt", "tom tat", "tóm tăt" -> đều là "TÓM TẮT" (KHÔNG PHẢI lệnh "tắt" ứng dụng/video!).
- "video mày", "file mày", "bài mày", "cái mày" -> đều là "video này / file này / bài này".
- "outube" -> YouTube, "chẹc" -> check, "trôi" -> tôi.
- QUY TẮC ĐƯỜNG LINK URL: Khi người dùng dán `http://` hoặc `https://` kèm lời nhắn:
  + Trừ khi họ nói rõ "mở link này / bật video này lên trình duyệt" (-> `sysadmin`), mọi trường hợp còn lại (tóm tắt, xem nội dung, phân tích, hỏi về link đó) BẮT BUỘC chọn `execution_mode="direct"`, `direct_agent_id="research"`!
- Môi trường cố định là máy {_OS_LABEL}. Ưu tiên is_clear=true cho hầu hết trường hợp.
Chỉ xuất JSON hợp lệ."""


_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_ATTACH_TAG_RE = re.compile(
    r"\[Tệp đính kèm đã lưu trong workspace/sandbox:\s*([^\]]+)\]",
    re.IGNORECASE,
)
_CODE_ATTACH_EXTS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".rb", ".php", ".sh",
    ".bash", ".ps1", ".sql",
}
_OPEN_BROWSER_VERBS_RE = re.compile(
    r"\b(mở|mo|bật|bat|phát|phat|open|launch|play)\b",
    re.IGNORECASE | re.UNICODE,
)
_TELEX_SUMMARY_TYPO_RE = re.compile(
    r"\bto[,.;/m]s?\s*tắt\b",
    re.IGNORECASE | re.UNICODE,
)


def normalize_vietnamese_typos(text: str) -> str:
    """Sửa nhẹ các lỗi kẹt phím Telex phổ biến gây hiểu nhầm nghiêm trọng (như 'to,s tắt' -> 'tóm tắt')."""
    fixed = _TELEX_SUMMARY_TYPO_RE.sub("tóm tắt", text)
    fixed = re.sub(
        r"\b(video|link|bài|file|tệp|trang|đoạn)\s+mày\b",
        r"\1 này",
        fixed,
        flags=re.IGNORECASE | re.UNICODE,
    )
    return fixed


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


class SemanticRouter:
    """Bộ định tuyến ngữ nghĩa tầng đầu chạy trên CPU (~15ms, 0 VRAM) bằng model embedding sẵn có."""

    def __init__(
        self,
        embedder: Any = None,
        embedder_provider: Callable[[], Any] | None = None,
        min_score: float = SEMANTIC_MIN_SCORE,
        min_margin: float = SEMANTIC_MIN_MARGIN,
        prototypes: dict[str, list[str]] | None = None,
    ) -> None:
        self._embedder = embedder
        self._embedder_provider = embedder_provider
        self.min_score = min_score
        self.min_margin = min_margin
        self._prototypes = prototypes or ROUTE_PROTOTYPES
        self._proto_matrices: dict[str, np.ndarray] | None = None

    def _get_embedder(self) -> Any:
        if self._embedder is not None:
            return self._embedder
        if self._embedder_provider is not None:
            try:
                self._embedder = self._embedder_provider()
            except Exception:
                return None
        return self._embedder

    def _ensure_prototypes_embedded(self) -> dict[str, np.ndarray] | None:
        if self._proto_matrices is not None:
            return self._proto_matrices
        embedder = self._get_embedder()
        if embedder is None:
            return None

        matrices: dict[str, np.ndarray] = {}
        try:
            for route_name, phrases in self._prototypes.items():
                prefixed = [f"passage: {p}" for p in phrases]
                vecs = [
                    _l2_normalize(np.asarray(v, dtype=np.float32))
                    for v in embedder.embed(prefixed)
                ]
                if vecs:
                    matrices[route_name] = np.vstack(vecs)
        except Exception:
            return None

        self._proto_matrices = matrices
        return self._proto_matrices

    def classify(self, text: str) -> tuple[str, float, float] | None:
        """Trả về (route_name, best_score, margin) nếu vượt ngưỡng tin cậy, ngược lại trả None để fallback LLM."""
        matrices = self._ensure_prototypes_embedded()
        if not matrices:
            return None
        embedder = self._get_embedder()
        if embedder is None:
            return None

        try:
            raw_vecs = list(embedder.embed([f"query: {text.strip()}"]))
            if not raw_vecs:
                return None
            q_vec = _l2_normalize(np.asarray(raw_vecs[0], dtype=np.float32))
        except Exception:
            return None

        scores: list[tuple[str, float]] = []
        for route_name, mat in matrices.items():
            sim = float(np.max(mat @ q_vec))
            scores.append((route_name, sim))

        scores.sort(key=lambda item: item[1], reverse=True)
        if not scores:
            return None

        best_route, best_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else 0.0
        margin = best_score - second_score
        if best_score >= self.min_score and margin >= self.min_margin:
            return best_route, best_score, margin
        return None


class GatekeeperAgent:
    """Bộ phân luồng 2 tầng: Semantic Router trên CPU (~15ms) -> fallback LLM Gatekeeper."""

    def __init__(
        self,
        llm_client: OllamaClient,
        workspace_root: Path | None = None,
        embedder: Any = None,
        embedder_provider: Callable[[], Any] | None = None,
        enable_semantic_router: bool = True,
    ) -> None:
        self.llm = llm_client
        self.role_cfg = get_role_config("gatekeeper", model_name=llm_client.model)
        self.workspace_root = (workspace_root or (PROJECT_ROOT / "workspace")).resolve()
        self.semantic_router: SemanticRouter | None = (
            SemanticRouter(embedder=embedder, embedder_provider=embedder_provider)
            if enable_semantic_router and (embedder is not None or embedder_provider is not None)
            else None
        )

    def _read_workspace_overview(self) -> str:
        sandbox_dir = self.workspace_root / "sandbox"
        if not sandbox_dir.exists():
            return "(trống)"
        entries = [
            f"{'[DIR]' if p.is_dir() else '[FILE]'} {p.name}"
            for p in sorted(sandbox_dir.iterdir(), key=lambda x: x.name.lower())
            if p.name != ".gitkeep"
        ][:30]
        return ", ".join(entries) if entries else "(trống)"

    @staticmethod
    def _is_complex_or_chain(text: str, conversation_context: str) -> bool:
        if "Yêu cầu đang chờ làm rõ:" in conversation_context:
            return True
        if len(text.split()) > 40:
            return True
        if _CHAIN_OR_COMPLEX_RE.search(text):
            return True
        return False

    @staticmethod
    def _decision_from_semantic_route(
        route_name: str,
        cleaned_request: str,
        score: float | None = None,
        margin: float | None = None,
    ) -> GatekeeperDecision:
        rounded_score = round(float(score), 4) if score is not None else None
        rounded_margin = round(float(margin), 4) if margin is not None else None
        if route_name == "chat":
            return GatekeeperDecision(
                is_clear=True,
                execution_mode="chat",
                action_brief=cleaned_request[:120],
                routed_by="semantic_router",
                router_score=rounded_score,
                router_margin=rounded_margin,
            )
        if route_name == "dev":
            return GatekeeperDecision(
                is_clear=True,
                execution_mode="single_crew",
                target_crews=[2],
                direct_agent_id="dev",
                action_brief=cleaned_request[:120],
                routed_by="semantic_router",
                router_score=rounded_score,
                router_margin=rounded_margin,
            )
        crew_id = AGENT_TO_CREW.get(route_name, 3)
        return GatekeeperDecision(
            is_clear=True,
            execution_mode="direct",
            target_crews=[crew_id],
            direct_agent_id=route_name,
            action_brief=cleaned_request[:120],
            routed_by="semantic_router",
            router_score=rounded_score,
            router_margin=rounded_margin,
        )

    def _apply_url_guard(self, cleaned_request: str, decision: GatekeeperDecision) -> GatekeeperDecision:
        """Khóa định tuyến URL bằng Python: có URL luôn is_clear=True; không có động từ mở trình duyệt -> ép sang research."""
        if _URL_RE.search(cleaned_request):
            decision.is_clear = True
            decision.clarifying_questions = []
            if not _OPEN_BROWSER_VERBS_RE.search(cleaned_request):
                if decision.execution_mode == "chat" or (
                    decision.execution_mode == "direct" and decision.direct_agent_id == "sysadmin"
                ):
                    decision.execution_mode = "direct"
                    decision.direct_agent_id = "research"
                    decision.target_crews = [3]
        return decision

    def _apply_attachment_guard(self, cleaned_request: str, decision: GatekeeperDecision) -> GatekeeperDecision:
        """Khóa định tuyến tệp/ảnh đính kèm: luồng chat không có công cụ read_file/OCR nên tự chuyển sang research (hoặc dev với tệp mã nguồn)."""
        m = _ATTACH_TAG_RE.search(cleaned_request)
        if not m or decision.execution_mode != "chat":
            return decision
        names = [n.strip() for n in m.group(1).split(",") if n.strip()]
        is_code = bool(names) and all(Path(n).suffix.lower() in _CODE_ATTACH_EXTS for n in names)
        decision.is_clear = True
        decision.clarifying_questions = []
        decision.execution_mode = "direct"
        decision.direct_agent_id = "dev" if is_code else "research"
        decision.target_crews = [AGENT_TO_CREW[decision.direct_agent_id]]
        return decision

    def analyze(self, user_request: str, conversation_context: str = "") -> GatekeeperDecision:
        cleaned_request = normalize_vietnamese_typos(user_request)

        # Tầng 1: Semantic Router nhanh trên CPU (~15ms, 0 VRAM) cho các yêu cầu rõ ràng, không phức tạp/chain
        if (
            self.semantic_router is not None
            and not _URL_RE.search(cleaned_request)
            and not self._is_complex_or_chain(cleaned_request, conversation_context)
        ):
            match = self.semantic_router.classify(cleaned_request)
            if match is not None:
                route_name, best_score, margin = match
                decision = self._decision_from_semantic_route(
                    route_name,
                    cleaned_request,
                    score=best_score,
                    margin=margin,
                )
                return self._apply_attachment_guard(
                    cleaned_request, self._apply_url_guard(cleaned_request, decision)
                )

        # Tầng 2: Fallback sang LLM Gatekeeper khi độ tin cậy thấp, có URL hoặc tác vụ phức tạp/chain
        overview = self._read_workspace_overview()
        prompt_parts = [f"Các tệp hiện có trong workspace/sandbox: {overview}"]
        if conversation_context:
            prompt_parts.append(f"Lịch sử trò chuyện gần đây:\n{conversation_context}")
        prompt_parts.append(f"Tin nhắn mới của người dùng:\n{cleaned_request}")
        prompt = "\n\n".join(prompt_parts)

        messages = [
            {"role": "system", "content": GATEKEEPER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        schema = GatekeeperDecision.model_json_schema()
        props = schema.get("properties")
        if isinstance(props, dict):
            props.pop("router_score", None)
            props.pop("router_margin", None)
        response = self.llm.chat(
            messages=messages,
            role_cfg=self.role_cfg,
            json_schema=schema,
            tools=None,
        )
        raw_content = response.get("message", {}).get("content", "{}")
        decision = GatekeeperDecision.model_validate_json(raw_content)
        decision.routed_by = "llm"
        return self._apply_attachment_guard(
            cleaned_request, self._apply_url_guard(cleaned_request, decision)
        )

    @staticmethod
    def format_mode_summary(decision: GatekeeperDecision) -> str:
        if decision.execution_mode == "chat":
            return "Trò chuyện trực tiếp (chat)"
        if decision.execution_mode == "direct":
            agent_id = decision.direct_agent_id or "dev"
            return f"Fast Path (direct): Agent {agent_id}"
        if decision.execution_mode == "single_crew":
            if decision.target_crews:
                cid = decision.target_crews[0]
                return f"Đơn tổ (single_crew): {CREW_LABELS.get(cid, f'Tổ {cid}')}"
            return "Đơn tổ (single_crew)"
        chain_names = " -> ".join(f"Tổ {c}" for c in decision.target_crews)
        return f"Chuỗi nối tiếp (chain): {chain_names}"

    @classmethod
    def render_action_brief(cls, decision: GatekeeperDecision) -> str:
        """Giữ hàm tương thích cho chế độ strict / kiểm thử khi cần xem tóm tắt kế hoạch."""
        actions_str = (
            "; ".join(decision.planned_actions)
            if decision.planned_actions
            else "Chỉ xử lý an toàn trong workspace/sandbox/"
        )
        return (
            f"1. Tôi hiểu bạn muốn: {decision.action_brief}\n"
            f"2. Chế độ & Tổ xử lý: {cls.format_mode_summary(decision)}\n"
            f"3. Các hành động dự kiến trên máy/file: {actions_str}\n"
            f"4. Xác nhận: [Y] Đồng ý chạy / [N] Hủy / [Gõ thêm để sửa ý]"
        )

    @staticmethod
    def render_clarifying_questions(decision: GatekeeperDecision) -> str:
        if len(decision.clarifying_questions) == 1:
            return decision.clarifying_questions[0]
        return "\n".join(f"- {q}" for q in decision.clarifying_questions)
