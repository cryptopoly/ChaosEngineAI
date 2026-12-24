"""Which model to recommend for each job, by output quality: the ranks, as data.

A job is something a person wants made (a picture, a clip from a picture, a song). Its ``ranks`` list the
catalogue's models best first. One rank is one model in every pack the catalogue has of it, in the order to
prefer them (a pack that does not run on this computer is skipped). ``reason`` is the one line a person reads.
``source`` and ``checked`` say where the rank comes from and when it was read; ``thin`` marks a rank that rests
on the maker's own figures or on an older release of the same model, with no independent comparison.

A model that is not listed has no rank: it is never called worse, and it is recommended only when no ranked
model runs on the computer but it can do the job: the newest such model (``UNRANKED`` and the lines beside it are what
a person then reads, marked thin).
``fallback`` names another job whose ranks order those stand-ins first, with its own line: music without vocals
falls back to the song models, which make it when the lyrics are left out. A job with no ranks has no evidence
good enough to rank on. ``helpers.model_advice`` turns the ranks into the pick for one
computer (the best that fits comfortably, and a faster one when the gap in time is large); no code names a model.

Sources read on 2026-12-14. "Blind votes" are public arenas where people choose between two unlabelled results.
"""

from __future__ import annotations

from typing import Any

from backend_service.helpers.said import Said

_AA_IMAGE = "Artificial Analysis text-to-image arena, open weights"
_AA_EDIT = "Artificial Analysis image editing arena, open weights"
_AA_I2V = "Artificial Analysis image-to-video arena, open weights"
_AA_T2V = "Artificial Analysis text-to-video arena, open weights"
_AA_MUSIC = "Artificial Analysis music arena, instrumental"
_CHECKED = "2026-12-14"
_H3_CHECKED = "2026-12-21"

_SCORECARD = "our tool-call scorecard, November 2026 (hub: research/tool-call-scorecard-2026-11.md)"
_NO_VOICE_RANK = ("the app's own default; no independent comparison covers the catalogue's speech models "
                  "(Artificial Analysis speech arena lists only relatives of two)")
_CLONE_SOURCE = ("EchoBench (five cloning models), a cross-language cloning study (arXiv 2604.26136), a Spanish "
                 "cloning benchmark (rioplatense-tts-bench), the VoxCPM2 report (arXiv 2606.06928), Artificial "
                 "Analysis same-voice arena")
_CLONE_CHECKED = "2026-12-20"
_NO_STT_RANK = "the app's own default order; no speech to text board was read"


def _line(key: str, text: str) -> Said:
    """The line a person reads, and its key in the page's catalogue (studio.json, ``adviceText``)."""
    return Said(text, {"key": key})


# Said of a model picked only because nothing ranked runs on the computer: the only model that can do the job there, the
# newest of several (or as new as another), or one of several (it is installed already, and a newer one is not).
UNRANKED = _line("unranked", "No ranking found for this model. It is the one that can do this on this computer.")
UNRANKED_NEWEST = _line("unrankedNewest", "No ranking found for this model. No newer one can do this on this computer.")
UNRANKED_ABLE = _line("unrankedAble", "No ranking found for this model. It can do this on this computer.")

_QWEN_IMAGE_2_1 = ["Qwen/Qwen-Image-2.1-mflux-q8", "Qwen/Qwen-Image-2.1-mflux", "leejet/Qwen-Image-2.1-GGUF-q4k"]
_FLUX_3_KLEIN = [
    "black-forest-labs/flux-3-image-klein-mflux",
    "leejet/flux-3-image-klein-GGUF-q8",
    "black-forest-labs/flux-3-image-klein",
    "leejet/flux-3-image-klein-GGUF-q4k",
]
_H3 = ["leejet/MiniMax-H3-GGUF~fl2va-pruned-q4km"]  # territory-limited: picked only once its licence is confirmed
_LTX_2_5 = ["dgrauet/ltx-2.5-mlx-q4", "Lightricks/LTX-2.5-Diffusers~nf4", "Lightricks/LTX-2.5-Diffusers"]
_LTX_2_3 = [
    "dgrauet/ltx-2.3-mlx-q4",
    "OzzyGT/LTX-2.3-Distilled-bnb-nf4",
    "diffusers/LTX-2.3-Distilled-Diffusers",
    "diffusers/LTX-2.3-Diffusers",
]

ADVICE_JOBS: dict[str, dict[str, Any]] = {
    "pictures": {
        "kind": "image",
        "ranks": [
            {
                "models": _QWEN_IMAGE_2_1,
                "reason": _line("qwenImage21", "Rated the best open picture model in public blind votes, and the best at written text."),
                "source": f"{_AA_IMAGE}: Elo 1045; arena.ai text-to-image board (8 Dec 2026): best open model",
                "checked": _CHECKED,
            },
            {
                "models": _FLUX_3_KLEIN,
                "reason": _line("flux3Klein", "Close behind the best open picture model in public blind votes, and much quicker."),
                "source": f"{_AA_IMAGE}: Elo 1038",
                "checked": _CHECKED,
            },
            {
                "models": ["leejet/Ideogram-4.6-dev-GGUF-q4km"],
                "reason": _line("ideogram46", "Strong at written text and layout. Ranked from its earlier release: these weights have no votes yet."),
                "source": f"{_AA_IMAGE}: Ideogram 4.0 (Quality) Elo 1024; the 4.6 dev weights are not listed "
                          "(the hosted Ideogram 4.6 (High) is, at Elo 982)",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["black-forest-labs/FLUX.2-dev"],
                "reason": _line("flux2Dev", "Detailed, photoreal pictures; needs a very large amount of memory."),
                "source": f"{_AA_IMAGE}: Elo 1000",
                "checked": _CHECKED,
            },
            {
                "models": ["Tongyi-MAI/Z-Image-Turbo"],
                "reason": _line("zImageTurbo", "Quick photoreal pictures, a step behind the newest models in public blind votes."),
                "source": f"{_AA_IMAGE}: Elo 934",
                "checked": _CHECKED,
            },
            {
                "models": ["Qwen/Qwen-Image"],
                "reason": _line("qwenImage", "The first Qwen-Image: good written text, behind its successor in public blind votes."),
                "source": f"{_AA_IMAGE}: Elo 911",
                "checked": _CHECKED,
            },
            {
                "models": ["black-forest-labs/FLUX.2-klein-4B-mflux", "black-forest-labs/FLUX.2-klein-4B"],
                "reason": _line("flux2Klein", "A small, quick model with an open licence; well behind the best in public blind votes."),
                "source": f"{_AA_IMAGE}: Elo 835",
                "checked": _CHECKED,
            },
            {
                "models": [
                    "black-forest-labs/FLUX.1-dev-mflux",
                    "black-forest-labs/FLUX.1-dev",
                    "black-forest-labs/FLUX.1-dev-nunchaku-int4",
                    "leejet/FLUX.1-dev-gguf-q4k",
                ],
                "reason": _line("flux1Dev", "An older model that many add-on styles were made for; behind the newer ones in public blind votes."),
                "source": f"{_AA_IMAGE}: Elo 811",
                "checked": _CHECKED,
            },
            {
                "models": [
                    "black-forest-labs/FLUX.1-schnell-mflux",
                    "black-forest-labs/FLUX.1-schnell",
                    "black-forest-labs/FLUX.1-schnell-nunchaku-int4",
                    "leejet/FLUX.1-schnell-gguf-q4k",
                ],
                "reason": _line("flux1Schnell", "Very quick drafts with an open licence; the lowest rated of the models listed here."),
                "source": f"{_AA_IMAGE}: Elo 740",
                "checked": _CHECKED,
            },
        ],
    },
    # No public board measures how well a model keeps one character across pictures. The rank below is the picture
    # editing board, limited to the packs that draw from reference pictures here.
    "pictures-look": {
        "kind": "image",
        "ranks": [
            {
                "models": [
                    "black-forest-labs/flux-3-image-klein-mflux",
                    "leejet/flux-3-image-klein-GGUF-q8",
                    "leejet/flux-3-image-klein-GGUF-q4k",
                ],
                "reason": _line("lookFlux3Klein", "Keeps a character's look from up to 4 pictures; the top-rated picture editing model that does this here."),
                "source": f"{_AA_EDIT}: Elo 1066, the highest of the models that take reference pictures here",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["leejet/Ideogram-4.6-dev-GGUF-q4km"],
                "reason": _line("lookIdeogram46", "Also draws from up to 4 pictures of a character. No public votes on these weights yet."),
                "source": f"{_AA_EDIT}: the 4.6 dev weights are not listed, so placed after the listed model "
                          "(the hosted Ideogram 4.6 (High) is listed at Elo 1088)",
                "checked": _CHECKED,
                "thin": True,
            },
        ],
    },
    "clip-from-picture": {
        "kind": "video",
        "ranks": [
            {
                "models": _H3,
                "reason": _line("pictureClipH3", "The top-rated open model for clips from a picture in public blind votes, with sound."),
                "source": f"{_AA_I2V} v2.1: MiniMax H3 (768p) Elo 1132, first",
                "checked": _H3_CHECKED,
            },
            {
                "models": _LTX_2_5,
                "reason": _line("pictureClipLtx25", "The top-rated open model here for clips from a picture; follows a start and an end picture, with sound."),
                "source": f"{_AA_I2V}: LTX-2.5 Pro Elo 914, Fast 913",
                "checked": _CHECKED,
            },
            {
                "models": _LTX_2_3,
                "reason": _line("pictureClipLtx23", "Second for clips from a picture in public blind votes; follows a start and an end picture, with sound."),
                "source": f"{_AA_I2V}: LTX-2.3 Pro Elo 837, Fast 828",
                "checked": _CHECKED,
            },
        ],
    },
    "clip-from-words": {
        "kind": "video",
        "ranks": [
            {
                "models": _H3,
                "reason": _line("wordsClipH3", "The top-rated open model for clips from words in public blind votes, with sound."),
                "source": f"{_AA_T2V} v2.1: MiniMax H3 (768p) Elo 1161, first among open weights",
                "checked": _H3_CHECKED,
            },
            {
                "models": _LTX_2_5,
                "reason": _line("wordsClipLtx25", "The top-rated open model here for clips from words in public blind votes, with sound."),
                "source": f"{_AA_T2V}: LTX-2.5 Fast Elo 933, Pro 932",
                "checked": _CHECKED,
            },
            {
                "models": [*_LTX_2_3, "prince-canuma/LTX-2.3-dev", "prince-canuma/LTX-2.3-distilled"],
                "reason": _line("wordsClipLtx23", "Second for clips from words in public blind votes, with sound."),
                "source": f"{_AA_T2V}: LTX-2.3 Pro Elo 878, Fast 827",
                "checked": _CHECKED,
            },
        ],
    },
    # Songs: no public board lists these packs. The order is the makers' own (newest and largest first). The hosted
    # ACE Music v1 leads the Artificial Analysis vocals board (Elo 1159); the open Flash weights are not on it.
    "song": {
        "kind": "music",
        "ranks": [
            {
                "models": ["ACE-Music/ACE-Music-V1-Flash"],
                "reason": _line("songAceMusic", "Its maker's newest song model, with vocals in 30 languages. Ranked on the maker's own tests only."),
                "source": "ACE Music's WildSongBench figures (6.582); no independent comparison of these weights "
                          "(Artificial Analysis music arena, vocals, lists only the hosted ACE Music v1: Elo 1159, first)",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["ACE-Step/acestep-v15-xl-turbo"],
                "reason": _line("songAceStepXl", "The large ACE-Step 1.5: its maker rates its sound above the standard model. No independent ranking."),
                "source": "ACE-Step 1.5 XL model card",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["ACE-Step/Ace-Step1.5"],
                "reason": _line("songAceStep", "Quick songs with vocals from the standard ACE-Step 1.5. No independent ranking."),
                "source": "ACE-Step 1.5 model card",
                "checked": _CHECKED,
                "thin": True,
            },
        ],
    },
    "instrumental": {
        "kind": "music",
        # ACE-Step 1.5 and ACE Music V1 Flash take an instrumental request (their rows list it under "makes").
        "fallback": {
            "job": "song",
            "reason": _line("songWithoutVocals", "Makes music without vocals too. No ranking for that: it is the best song model that runs here."),
        },
        "ranks": [
            {
                "models": ["stabilityai/stable-audio-3-medium"],
                "reason": _line("stableAudioMedium", "The top-rated model here for music without vocals in public blind votes."),
                "source": f"{_AA_MUSIC}: Elo 989",
                "checked": _CHECKED,
            },
            {
                "models": ["stabilityai/stable-audio-3-small-music"],
                "reason": _line("stableAudioSmall", "Behind the medium model for music without vocals in public blind votes, and far lighter."),
                "source": f"{_AA_MUSIC}: Elo 942",
                "checked": _CHECKED,
            },
        ],
    },
    "sound": {
        "kind": "music",
        "ranks": [
            {
                "models": ["stabilityai/stable-audio-3-small-sfx"],
                "reason": _line("soundStableAudio3", "Stability's newest sound effects model. Ahead of Stable Audio Open on its maker's own tests only."),
                "source": "Stable Audio 3 paper (arXiv 2605.17991), the authors' own figures",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["stabilityai/stable-audio-open-small", "stabilityai/stable-audio-open-1.0"],
                "reason": _line("soundStableAudioOpen", "The earlier Stable Audio for sound effects. Behind Stable Audio 3 on its maker's own tests only."),
                "source": "Stable Audio 3 paper (arXiv 2605.17991), the authors' own figures",
                "checked": _CHECKED,
                "thin": True,
            },
        ],
    },
    # Speech: the public voice boards list none of the catalogue's releases, only relatives of two
    # (the first Chatterbox, Elo 1021, and a hosted Qwen3 TTS, Elo 928, on the Artificial Analysis speech arena), and
    # the makers' own figures do not agree with each other. No rank until there is a fair comparison.
    # So these orders are the app's own defaults (the natural-voice model its install card offers and the
    # dictation defaults), every one marked thin and said so in its line. A model
    # outside them gets no mark at all (``standIn`` off): nothing says which of the others is better.
    # A comfortable fit goes first (``comfortFirst``): a voice model stays loaded beside the desktop and other work.
    "speech": {
        "kind": "voice",
        "standIn": False,
        "comfortFirst": True,
        "ranks": [
            {
                "models": ["qwen3-tts-custom-1.7b", "qwen3-tts-custom-1.7b-cuda"],
                "reason": _line("speechLarge", "The app's default for natural voices: nine preset voices that follow a written style. "
                          "No independent ranking covers these voices."),
                "source": _NO_VOICE_RANK,
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["qwen3-tts-custom-0.6b", "qwen3-tts-custom-0.6b-cuda"],
                "reason": _line("speechSmall", "The same nine preset voices in less memory; it ignores the style instruction. "
                          "No independent ranking covers these voices."),
                "source": _NO_VOICE_RANK,
                "checked": _CHECKED,
                "thin": True,
            },
        ],
    },
    # Cloned voices (B0154, read 2026-12-20): no public arena lists these releases, so the order rests on automatic
    # likeness and word-error scores from independent comparisons and the makers' own tables; still thin.
    "voice-clone": {
        "kind": "voice",
        "standIn": False,
        "comfortFirst": True,
        "ranks": [
            {
                "models": ["voxcpm2", "voxcpm2-cuda"],
                "reason": _line("cloneVoxCpm2", "The closest likeness in independent cloning tests, in 30 languages. No public listening "
                          "ranking covers it."),
                "source": _CLONE_SOURCE,
                "checked": _CLONE_CHECKED,
                "thin": True,
            },
            {
                "models": ["qwen3-tts-1.7b", "qwen3-tts-1.7b-cuda"],
                "reason": _line("cloneQwenLarge", "The fewest word errors in independent cloning tests; likeness a step behind VoxCPM2."),
                "source": _CLONE_SOURCE,
                "checked": _CLONE_CHECKED,
                "thin": True,
            },
            {
                "models": ["qwen3-tts-0.6b", "qwen3-tts-0.6b-cuda"],
                "reason": _line("cloneQwenSmall", "The smaller Qwen3-TTS: a good likeness in less memory. Only its makers' figures rate it."),
                "source": "Qwen3-TTS model card, the makers' own figures",
                "checked": _CLONE_CHECKED,
                "thin": True,
            },
            {
                "models": ["chatterbox-mtl", "chatterbox-mtl-cuda"],
                "reason": _line("cloneChatterbox", "23 languages. No independent rating of this version; the first Chatterbox trails "
                          "in public tests."),
                "source": _CLONE_SOURCE,
                "checked": _CLONE_CHECKED,
                "thin": True,
            },
        ],
    },
    # Speech to text: no board was read for it (hub research 2026-12-14 has none). The order is the app's defaults:
    # the GPU model where it runs, then the Mac default, then the model that runs anywhere.
    "speech-to-text": {
        "kind": "stt",
        "standIn": False,
        "comfortFirst": True,
        "ranks": [
            {
                "models": ["qwen3-asr-1.7b"],
                "reason": _line("textQwenAsr", "The app's default on an NVIDIA GPU: 30 languages, and it finds the language itself. "
                          "No ranking was checked for speech to text."),
                "source": _NO_STT_RANK,
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["parakeet-tdt-v3"],
                "reason": _line("textParakeet", "Very fast for 25 European languages, and the app's default where it runs. "
                          "No ranking was checked for speech to text."),
                "source": _NO_STT_RANK,
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["whisper-large-v3-turbo"],
                "reason": _line("textWhisper", "Works on any computer in 99 languages. No ranking was checked for speech to text."),
                "source": _NO_STT_RANK,
                "checked": _CHECKED,
                "thin": True,
            },
        ],
    },
    # The project lead of a film: a chat model that calls the Studio tools turn after turn. The lead steps aside for
    # each render, so it is judged on its own memory. First is the one model that has led a whole test film here
    # (14 December 2026, brief to finished render, no help). Below it, the order of the tool-call scorecard
    # (scripts/tool-call-scorecard.py, runs of November 2026: right values in 50 of 60, 29 of 36, 21 of 36, 16 of 36
    # and 14 of 36 replies): single tool calls, not a film, so thin. Only rows the catalogue marks as using tools.
    # ``rankFirst``: a tight fit of a better rank beats a roomy fit of a lower one, since nothing renders beside it.
    "film-lead": {
        "kind": "text",
        "standIn": False,
        "rankFirst": True,
        "ranks": [
            {
                "models": ["ggml-org/Qwen4-35B-A3B-GGUF"],
                "reason": _line("leadProven", "It led a whole test film by itself here, from the brief to the finished film."),
                "source": "our own test film, 14 December 2026 (hub: progress/studio-projects-ux-review-2.md)",
                "checked": _CHECKED,
            },
            {
                "models": ["Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed", "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
                           "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"],
                "reason": _line("leadSmallerBuild", "A smaller build of the model that led a whole test film by itself here. This build was not the one tried."),
                "source": "our own test film, 14 December 2026, with another build of the same model",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["lmstudio-community/Qwen3.8-27B-GGUF", "mlx-community/Qwen3.8-27B-4bit",
                           "Vontra/Qwen3.8-27B-MLX-4bit", "ggml-org/Qwen3.8-27B-GGUF", "mlx-community/Qwen3.8-27B-8bit"],
                "reason": _line("leadBestOfRest", "The best of the rest at calling the Studio's tools in our own short test. Not tried on a whole film."),
                "source": _SCORECARD + ": right values in 50 of 60 replies",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "lmstudio-community/Qwen3.6-35B-A3B-GGUF",
                           "ggml-org/Qwen3.6-35B-A3B-GGUF", "mlx-community/Qwen3.6-35B-A3B-4bit"],
                "reason": _line("leadQuick", "Good at calling the Studio's tools in our own short test, and quick. Not tried on a whole film."),
                "source": _SCORECARD + ": right values in 29 of 36 replies",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                           "lmstudio-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                           "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"],
                "reason": _line("leadLooksUp", "Calls the Studio's tools, but often looks things up first, in our own short test. Not tried on a whole film."),
                "source": _SCORECARD + ": right values in 21 of 36 replies",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["google/gemma-4-12B-it-qat-q4_0-gguf"],
                "reason": _line("leadSmall", "Small, and it calls the Studio's tools, though it got under half right in our own short test. Not tried on a whole film."),
                "source": _SCORECARD + ": right values in 16 of 36 replies",
                "checked": _CHECKED,
                "thin": True,
            },
        ],
    },
    "picture-upscale": {
        "kind": "image-upscale",
        "ranks": [
            {
                "models": ["kandinsky-imagesr-2-0"],
                "reason": _line("pictureUpscaler", "The picture upscaler offered here. No independent comparison found."),
                "source": "Kandinsky ImageSR 2.0 model card",
                "checked": _CHECKED,
                "thin": True,
            },
        ],
    },
    "video-upscale": {
        "kind": "video-upscale",
        "ranks": [
            {
                "models": ["seedvr2-3b-mlx", "flashvsr-plus-turbo"],
                "reason": _line("videoUpscaleDetail", "Rebuilds real detail where the fast upscalers only sharpen; much slower. From its authors' own tests."),
                "source": "SeedVR2 and FlashVSR papers, the authors' own comparisons",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["realesrgan-x4plus"],
                "reason": _line("videoUpscaleStrong", "The stronger of the two fast upscalers, by its authors' account."),
                "source": "Real-ESRGAN repository notes",
                "checked": _CHECKED,
                "thin": True,
            },
            {
                "models": ["realesr-general-x4v3"],
                "reason": _line("videoUpscaleLight", "The lightest and quickest upscaler; fine for clean footage."),
                "source": "Real-ESRGAN repository notes",
                "checked": _CHECKED,
                "thin": True,
            },
        ],
    },
}


def ranked_ids(job: str) -> list[str]:
    """Every catalogue id the job ranks, best first."""
    return [model for rank in ADVICE_JOBS[job]["ranks"] for model in rank["models"]]
