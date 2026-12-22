//! Reading a file the person dropped on the window, and only such a file (SC-4).
//!
//! The desktop window takes file drops itself and gives the page their paths, which the page cannot open. The shell
//! writes down what the native drop event named, and `read_dropped_file` hands over one of those files, once. A path
//! the page makes up is refused, so the page never gains access to the disk.

use std::{
    collections::HashMap,
    fs::{self, File, Metadata, OpenOptions},
    io::Read,
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, PoisonError},
};
use tauri::{ipc::Response, AppHandle, DragDropEvent, Manager, State, WindowEvent};

/// The document types the chat takes: `CHAT_DOCUMENT_EXTENSIONS` in chatAttachments.ts, checked by its test.
const DOCUMENT_EXTENSIONS: &[&str] = &[
    "pdf", "txt", "md", "rst", "csv", "json", "yaml", "yml", "toml", "py", "js", "ts", "tsx", "jsx", "rs", "go",
    "java", "c", "cpp", "h", "hpp", "rb", "php", "swift", "kt", "html", "css", "sh",
];
const PICTURE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "gif", "webp", "bmp"];
const MAX_DOCUMENT_BYTES: u64 = 50 * 1024 * 1024;
const MAX_PICTURE_BYTES: u64 = 10 * 1024 * 1024;

/// The real file a dropped path named at that moment.
struct Dropped {
    path: PathBuf,
    identity: (u64, u64),
}

/// The files of the last drop, by the path the page was given.
#[derive(Default)]
pub(crate) struct DroppedFiles(Mutex<HashMap<PathBuf, Dropped>>);

impl DroppedFiles {
    fn files(&self) -> MutexGuard<'_, HashMap<PathBuf, Dropped>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A new drop replaces the one before it.
    fn record(&self, paths: &[PathBuf]) {
        let resolve = |given: &PathBuf| {
            let path = fs::canonicalize(given).ok()?;
            let identity = identity(&fs::metadata(&path).ok()?);
            Some((given.clone(), Dropped { path, identity }))
        };
        *self.files() = paths.iter().filter_map(resolve).collect();
    }

    /// The bytes of a dropped file. The error is a code the page turns into a sentence.
    fn read(&self, path: &Path) -> Result<Vec<u8>, &'static str> {
        let dropped = self.files().remove(path).ok_or("notDropped")?;
        read_unchanged(path, &dropped)
    }
}

fn size_cap(path: &Path) -> Option<u64> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    if PICTURE_EXTENSIONS.contains(&extension.as_str()) {
        return Some(MAX_PICTURE_BYTES);
    }
    DOCUMENT_EXTENSIONS.contains(&extension.as_str()).then_some(MAX_DOCUMENT_BYTES)
}

/// Tells one file from another that is put in its place: its number on its disk. Windows gives that only through a
/// system call of its own, so there it is when the file was made and last written.
#[cfg(unix)]
fn identity(info: &Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (info.dev(), info.ino())
}

#[cfg(windows)]
fn identity(info: &Metadata) -> (u64, u64) {
    use std::os::windows::fs::MetadataExt;
    (info.creation_time(), info.last_write_time())
}

fn read_unchanged(path: &Path, dropped: &Dropped) -> Result<Vec<u8>, &'static str> {
    // A link that was pointed somewhere else after the drop is not what the person dropped.
    if fs::canonicalize(path).map_err(|_| "unreadable")? != dropped.path {
        return Err("changed");
    }
    if !fs::metadata(&dropped.path).map_err(|_| "unreadable")?.is_file() {
        return Err("notAFile");
    }
    let cap = size_cap(&dropped.path).ok_or("unsupported")?;
    let file = open_itself(&dropped.path).map_err(|_| "unreadable")?;
    // Asked of the open file, so nothing can be swapped in after the check.
    if identity(&file.metadata().map_err(|_| "unreadable")?) != dropped.identity {
        return Err("changed");
    }
    read_capped(file, cap)
}

/// Opens `path` without following a link put in its place since it was resolved.
fn open_itself(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    options.open(path)
}

fn read_capped(file: File, cap: u64) -> Result<Vec<u8>, &'static str> {
    let info = file.metadata().map_err(|_| "unreadable")?;
    if !info.is_file() {
        return Err("notAFile");
    }
    if info.len() > cap {
        return Err("tooLarge");
    }
    // The file can grow while it is read, so the size is checked again on what came out.
    let mut bytes = Vec::with_capacity(info.len() as usize);
    file.take(cap + 1).read_to_end(&mut bytes).map_err(|_| "unreadable")?;
    if bytes.len() as u64 > cap {
        return Err("tooLarge");
    }
    Ok(bytes)
}

/// Writes down the files of a native drop. The page has no way to call this.
pub(crate) fn remember(window: &tauri::Window, event: &WindowEvent) {
    if let WindowEvent::DragDrop(DragDropEvent::Drop { paths, .. }) = event {
        let dropped: State<'_, DroppedFiles> = window.state();
        dropped.record(paths);
    }
}

#[tauri::command]
pub(crate) async fn read_dropped_file(app: AppHandle, path: PathBuf) -> Result<Response, String> {
    let read = move || app.state::<DroppedFiles>().read(&path);
    let bytes = tauri::async_runtime::spawn_blocking(read).await.map_err(|_| "unreadable".to_string())?;
    bytes.map(Response::new).map_err(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own for one test, removed at its end.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("chaosengine-drop-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("test folder");
            Self(path)
        }

        fn file(&self, name: &str, text: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::write(&path, text).expect("test file");
            path
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn drop_of(paths: &[&PathBuf]) -> DroppedFiles {
        let dropped = DroppedFiles::default();
        dropped.record(&paths.iter().map(|path| (*path).clone()).collect::<Vec<_>>());
        dropped
    }

    #[test]
    fn a_dropped_file_is_read_once() {
        let folder = Folder::new("once");
        let notes = folder.file("Notes.TXT", "hello");
        let dropped = drop_of(&[&notes]);
        assert_eq!(dropped.read(&notes), Ok(b"hello".to_vec()));
        assert_eq!(dropped.read(&notes), Err("notDropped"));
    }

    #[test]
    fn a_path_that_was_not_dropped_is_refused() {
        let folder = Folder::new("other");
        let notes = folder.file("notes.txt", "hello");
        let secret = folder.file("secret.txt", "secret");
        let dropped = drop_of(&[&notes]);
        assert_eq!(dropped.read(&secret), Err("notDropped"));
        // Another spelling of a neighbour does not get in through the dropped file's folder either.
        assert_eq!(dropped.read(&folder.0.join("./secret.txt")), Err("notDropped"));
        assert_eq!(DroppedFiles::default().read(&notes), Err("notDropped"));
    }

    #[test]
    fn a_new_drop_replaces_the_old_one() {
        let folder = Folder::new("replace");
        let first = folder.file("first.md", "1");
        let second = folder.file("second.md", "2");
        let dropped = drop_of(&[&first]);
        dropped.record(std::slice::from_ref(&second));
        assert_eq!(dropped.read(&first), Err("notDropped"));
        assert_eq!(dropped.read(&second), Ok(b"2".to_vec()));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_pointed_elsewhere_after_the_drop_is_refused() {
        use std::os::unix::fs::symlink;
        let folder = Folder::new("swap");
        let notes = folder.file("notes.txt", "hello");
        let secret = folder.file("secret.txt", "secret");
        let link = folder.0.join("link.txt");
        symlink(&notes, &link).expect("link");
        let untouched = drop_of(&[&link]);
        assert_eq!(untouched.read(&link), Ok(b"hello".to_vec()));

        let dropped = drop_of(&[&link]);
        fs::remove_file(&link).expect("unlink");
        symlink(&secret, &link).expect("link again");
        assert_eq!(dropped.read(&link), Err("changed"));

        // The dropped file itself, replaced by a link.
        let dropped = drop_of(&[&notes]);
        fs::remove_file(&notes).expect("remove");
        symlink(&secret, &notes).expect("link in its place");
        assert_eq!(dropped.read(&notes), Err("changed"));
        assert!(open_itself(&notes).is_err());
    }

    #[test]
    fn another_file_put_in_its_place_after_the_drop_is_refused() {
        let folder = Folder::new("renamed");
        let notes = folder.file("notes.txt", "hello");
        let dropped = drop_of(&[&notes]);
        // Long enough for a file system that keeps times in steps (Windows goes by them).
        std::thread::sleep(std::time::Duration::from_millis(50));
        let secret = folder.file("secret.txt", "secret");
        fs::rename(&secret, &notes).expect("rename over it");
        assert_eq!(dropped.read(&notes), Err("changed"));
        assert_eq!(drop_of(&[&notes]).read(&notes), Ok(b"secret".to_vec()));
    }

    #[test]
    fn a_folder_is_refused() {
        let folder = Folder::new("folder");
        let inner = folder.0.join("papers.txt");
        fs::create_dir(&inner).expect("folder");
        assert_eq!(drop_of(&[&inner]).read(&inner), Err("notAFile"));
    }

    #[test]
    fn a_type_the_chat_does_not_take_is_refused() {
        let folder = Folder::new("type");
        for name in ["movie.mp4", "id_rsa", ".env", "archive.zip"] {
            let path = folder.file(name, "x");
            assert_eq!(drop_of(&[&path]).read(&path), Err("unsupported"), "{name}");
        }
    }

    #[test]
    fn a_file_over_the_cap_is_refused() {
        let folder = Folder::new("cap");
        for (name, cap) in [("big.pdf", MAX_DOCUMENT_BYTES), ("big.png", MAX_PICTURE_BYTES)] {
            let path = folder.file(name, "");
            // A sparse file: the size without the bytes.
            let file = OpenOptions::new().write(true).open(&path).expect("open");
            file.set_len(cap + 1).expect("grow");
            assert_eq!(drop_of(&[&path]).read(&path), Err("tooLarge"), "{name}");
        }
        // Grown past the cap after its size was read.
        let growing = folder.file("growing.txt", "12345");
        assert_eq!(read_capped(File::open(&growing).expect("open"), 4), Err("tooLarge"));
        assert_eq!(read_capped(File::open(&growing).expect("open"), 5), Ok(b"12345".to_vec()));
    }

    #[test]
    fn a_file_deleted_after_the_drop_is_unreadable() {
        let folder = Folder::new("gone");
        let notes = folder.file("notes.txt", "hello");
        let dropped = drop_of(&[&notes]);
        fs::remove_file(&notes).expect("remove");
        assert_eq!(dropped.read(&notes), Err("unreadable"));
    }
}
