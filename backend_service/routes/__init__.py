"""Route registration for the ChaosEngineAI backend API."""

from __future__ import annotations

from fastapi import FastAPI


def register_routes(app: FastAPI) -> None:
    from .auth import router as auth_router
    from .health import router as health_router
    from .models import router as models_router
    from .model_hub import router as model_hub_router
    from .chat import router as chat_router
    from .images import router as images_router
    from .video import router as video_router
    from .video_inputs import router as video_inputs_router
    from .video_upscale import router as video_upscale_router
    from .image_upscale import router as image_upscale_router
    from .benchmarks import router as benchmarks_router
    from .cache import router as cache_router
    from .server import router as server_router
    from .settings import router as settings_router
    from .setup import router as setup_router
    from .openai_compat import router as openai_compat_router
    from .ollama_compat import router as ollama_compat_router
    from .compare import router as compare_router
    from .html_challenges import router as html_challenges_router
    from .metrics import router as metrics_router
    from .finetuning import router as finetuning_router
    from .diagnostics import router as diagnostics_router
    from .storage import router as storage_router
    from .workspaces import router as workspaces_router
    from .voice import router as voice_router
    from .agent import router as agent_router
    from .storyboard import router as storyboard_router
    from .storyboard_films import router as storyboard_films_router
    from .storyboard_colour import router as storyboard_colour_router
    from .storyboard_editor import router as storyboard_editor_router
    from .storyboard_long import router as storyboard_long_router
    from .storyboard_flow import router as storyboard_flow_router
    from .storyboard_overview import router as storyboard_overview_router
    from .storyboard_lead import router as storyboard_lead_router
    from .storyboard_voices import router as storyboard_voices_router
    from .storyboard_sound import router as storyboard_sound_router
    from .music import router as music_router
    from .music_library import router as music_library_router
    from .skills import router as skills_router
    from .licence_gate import router as licence_gate_router
    from .cleanup import router as cleanup_router
    from .keep_going import router as keep_going_router

    app.include_router(auth_router)
    app.include_router(health_router)
    app.include_router(models_router)
    app.include_router(model_hub_router)
    app.include_router(chat_router)
    app.include_router(compare_router)
    app.include_router(html_challenges_router)
    app.include_router(images_router)
    app.include_router(image_upscale_router)
    app.include_router(video_router)
    app.include_router(video_inputs_router)
    app.include_router(video_upscale_router)
    app.include_router(benchmarks_router)
    app.include_router(cache_router)
    app.include_router(server_router)
    app.include_router(settings_router)
    app.include_router(setup_router)
    app.include_router(openai_compat_router)
    app.include_router(ollama_compat_router)
    app.include_router(metrics_router)
    app.include_router(finetuning_router)
    app.include_router(diagnostics_router)
    app.include_router(storage_router)
    app.include_router(workspaces_router)
    app.include_router(voice_router)
    app.include_router(agent_router)
    app.include_router(storyboard_router)
    app.include_router(storyboard_films_router)
    app.include_router(storyboard_colour_router)
    app.include_router(storyboard_editor_router)
    app.include_router(storyboard_long_router)
    app.include_router(storyboard_flow_router)
    app.include_router(storyboard_overview_router)
    app.include_router(storyboard_lead_router)
    app.include_router(storyboard_voices_router)
    app.include_router(storyboard_sound_router)
    app.include_router(music_router)
    app.include_router(music_library_router)
    app.include_router(skills_router)
    app.include_router(licence_gate_router)
    app.include_router(cleanup_router)
    app.include_router(keep_going_router)

    # Voice errors carry ``code``, ``message`` and ``action`` beside ``detail`` (voice studio UX audit, change 6).
    from backend_service import voice_errors

    voice_errors.install(app)
