/**
 * Every feature's style sheet, in the order the rules apply: of two equal rules the later sheet wins. The tabs load
 * when they are first opened, so their sheets are named here and not left to whichever tab opens first. main.tsx adds
 * styles.css and phone.css after these. A new sheet needs a line here (sheets.test.ts
 * says so; no test guards the order).
 */
import "../components/filterChips.css";
import "../components/models/models.css";
import "../components/studio/studio.css";
import "../features/models/hub/hub.css";
import "../components/performancePreview.css";
import "../components/outputImage.css";
import "../components/inputImagePicker.css";
import "../features/images/imageStudio.css";
import "../components/gallery/gallery.css";
import "../features/video/videoStudio.css";
import "../features/videoupscale/videoUpscale.css";
import "../features/voice/voiceStudio.css";
import "../features/music/musicStudio.css";
import "../features/storyboard/startFilm.css";
import "../features/storyboard/unsaved.css";
import "../features/storyboard/variations/variations.css";
import "../features/storyboard/quality.css";
import "../features/storyboard/plan.css";
import "../features/storyboard/song/song.css";
import "../features/storyboard/board/board.css";
import "../features/storyboard/preview/brand.css";
import "../features/storyboard/exportCheck.css";
import "../features/storyboard/editor/editor.css";
import "../features/storyboard/flow/pictures/making.css";
import "../features/storyboard/flow/style/flowRefs.css";
import "../features/storyboard/flow/rest/rest.css";
import "../features/storyboard/voices/voices.css";
import "../features/storyboard/pause.css";
import "../features/storyboard/flow/shots/shots.css";
import "../features/storyboard/shotEditor.css";
import "../features/storyboard/guide/guide.css";
import "../features/storyboard/flow/overview/overview.css";
import "../features/storyboard/flow/export/export.css";
import "../features/storyboard/colour/colour.css";
import "../features/storyboard/song/coverage.css";
import "../features/storyboard/mixer/clipSound.css";
import "../features/storyboard/mixer/mixerCut.css";
import "../features/storyboard/sound/sound.css";
import "../features/storyboard/flow/timeline/timeline.css";
import "../features/storyboard/flow/textLimit.css";
import "../features/storyboard/lead/lead.css";
import "../features/storyboard/projectNav.css";
import "../features/chat/chatThread.css";
import "../features/chat/chatComposer.css";
import "../components/modelLaunchModal.css";
import "../features/chat/compareView.css";
import "../features/chat/htmlChallenge.css";
import "../features/chat/messagePictures.css";
import "../features/benchmarks/benchmarks.css";
import "../features/dashboard/dashboard.css";
import "../features/server/serverActivity.css";
import "../features/server/server.css";
import "../features/settings/diagnosticsChips.css";
import "../features/settings/settings.css";
import "./workspaceHeader.css";
import "./modelFolderNotice.css";
