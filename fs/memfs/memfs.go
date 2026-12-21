// Package memfs implements an in-memory FileSystem suitable for use as
// the default backing store of a Bash sandbox. It supports regular
// files, directories, hard links (via shared content), symbolic links,
// permissions, mtime, and lazy file providers (see fs.FileInit).
//
// All operations are protected by an internal sync.RWMutex. The
// implementation aims for byte-identical behavior with the just-bash TS
// in-memory FS where the surfaces overlap.
package memfs

import (
	"context"
	"errors"
	"fmt"
	"io"
	iofs "io/fs"
	"os"
	"path"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	gobashfs "github.com/mark3labs/go-bash/fs"
)

// ErrByteBudgetExceeded is returned when a write or lazy materialization
// exceeds either the per-FS or shared byte budget.
var ErrByteBudgetExceeded = errors.New("filesystem byte budget exceeded")

// ErrProtectedPath is returned when Remove, RemoveAll, or Rename attempts to
// delete, move, or overwrite a protected path or any of its ancestors.
var ErrProtectedPath = errors.New("protected path")

// ByteBudget enforces a shared byte limit across multiple FS instances.
type ByteBudget struct {
	limit int64
	used  atomic.Int64
}

// NewByteBudget constructs a shared byte budget with the given non-negative limit.
func NewByteBudget(limit int64) (*ByteBudget, error) {
	if limit < 0 {
		return nil, errors.New("negative filesystem byte budget")
	}
	return &ByteBudget{limit: limit}, nil
}

// Used returns the currently reserved bytes.
func (b *ByteBudget) Used() int64 {
	return b.used.Load()
}

// Reserve attempts to reserve n bytes from the budget.
func (b *ByteBudget) Reserve(n int64) error {
	if n <= 0 {
		return nil
	}
	for {
		cur := b.used.Load()
		if n > b.limit-cur {
			return ErrByteBudgetExceeded
		}
		if b.used.CompareAndSwap(cur, cur+n) {
			return nil
		}
	}
}

// Release returns n bytes to the budget, clamping at zero.
func (b *ByteBudget) Release(n int64) {
	if n <= 0 {
		return
	}
	for {
		cur := b.used.Load()
		next := max(cur-n, 0)
		if b.used.CompareAndSwap(cur, next) {
			return
		}
	}
}

// Changes records file paths created/modified or deleted since ResetChanges.
type Changes struct {
	Written []string
	Deleted []string
}

// fileContent is the byte slice + metadata shared by all hard links to
// the same underlying file. A separate type lets us share it by pointer
// so writes through any link path become visible at every other link.
type fileContent struct {
	mu   sync.Mutex // protects data only; node-tree mutations use FS mu
	data []byte
}

type nodeKind int

const (
	kindFile nodeKind = iota
	kindDir
	kindSymlink
	kindLazy
)

// node is a single entry in the in-memory tree. Directory nodes have
// children; file nodes have shared content; symlink nodes have a target
// string; lazy nodes carry a provider closure that resolves on first read.
type node struct {
	kind    nodeKind
	mode    os.FileMode
	mtime   time.Time
	atime   time.Time
	content *fileContent // file & lazy after materialization
	target  string       // symlink
	lazy    func(context.Context) ([]byte, error)
	size    int64 // known size for unmaterialized lazy nodes
	parent  *node
	name    string
	entries map[string]*node // dir
}

// FS is the in-memory FileSystem.
type FS struct {
	mu   sync.RWMutex
	root *node
	// fsCtx is used by lazy providers when no caller context is
	// available (e.g. via the iofs.FS reads from WalkDir).
	fsCtx        context.Context
	maxBytes     int64
	usedBytes    int64
	sharedBudget *ByteBudget
	protected    map[string]struct{}
	writtenPaths map[string]struct{}
	deletedPaths map[string]struct{}
}

// New constructs an empty FS with a single root directory at "/".
func New() *FS {
	now := time.Now()
	root := &node{
		kind:    kindDir,
		mode:    0o755,
		mtime:   now,
		atime:   now,
		name:    "",
		entries: map[string]*node{},
	}
	root.parent = root
	return &FS{root: root, fsCtx: context.Background(), maxBytes: -1}
}

// SetMaxBytes sets a total regular-file content budget. Zero permits only empty files.
func (m *FS) SetMaxBytes(limit int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if limit < 0 {
		return errors.New("negative filesystem byte budget")
	}
	if m.usedBytes > limit {
		return errors.New("filesystem byte budget below current usage")
	}
	m.maxBytes = limit
	return nil
}

// SetContext sets the default context passed to lazy file providers.
// Call it during setup rather than per-request on a shared FS.
func (m *FS) SetContext(ctx context.Context) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if ctx == nil {
		ctx = context.Background()
	}
	m.fsCtx = ctx
}

// SetSharedBudget attaches a shared byte budget to this FS. Call Close when
// done to release all bytes reserved by this FS.
func (m *FS) SetSharedBudget(budget *ByteBudget) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.sharedBudget == budget {
		return nil
	}
	if budget != nil && m.usedBytes > 0 {
		if err := budget.Reserve(m.usedBytes); err != nil {
			return err
		}
	}
	if m.sharedBudget != nil && m.usedBytes > 0 {
		m.sharedBudget.Release(m.usedBytes)
	}
	m.sharedBudget = budget
	return nil
}

// Close clears the filesystem tree and releases any bytes reserved in the
// attached shared ByteBudget.
func (m *FS) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.sharedBudget != nil && m.usedBytes > 0 {
		m.sharedBudget.Release(m.usedBytes)
	}
	m.sharedBudget = nil
	m.usedBytes = 0
	m.root.entries = map[string]*node{}
	return nil
}

func (m *FS) reserveBytesLocked(n int64) error {
	if n <= 0 {
		return nil
	}
	if m.maxBytes >= 0 && n > m.maxBytes-m.usedBytes {
		return ErrByteBudgetExceeded
	}
	if m.sharedBudget != nil {
		if err := m.sharedBudget.Reserve(n); err != nil {
			return err
		}
	}
	m.usedBytes += n
	return nil
}

func (m *FS) releaseBytesLocked(n int64) {
	if n <= 0 {
		return
	}
	release := min(n, m.usedBytes)
	m.usedBytes -= release
	if m.sharedBudget != nil && release > 0 {
		m.sharedBudget.Release(release)
	}
}

// SetProtectedPaths replaces the set of paths protected from Remove,
// RemoveAll, and Rename (including deleting or moving an ancestor directory).
// Calling with no paths clears all protected paths.
func (m *FS) SetProtectedPaths(paths ...string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(paths) == 0 {
		m.protected = nil
		return
	}
	m.protected = make(map[string]struct{}, len(paths))
	for _, p := range paths {
		m.protected[gobashfs.Clean(translateOpenName(p))] = struct{}{}
	}
}

func (m *FS) affectsProtectedLocked(clean string, includeDescendants bool) bool {
	if len(m.protected) == 0 {
		return false
	}
	matches := func(target string) bool {
		if _, ok := m.protected[target]; ok {
			return true
		}
		if !includeDescendants {
			return false
		}
		if target == "/" {
			return true
		}
		prefix := target + "/"
		for p := range m.protected {
			if strings.HasPrefix(p, prefix) {
				return true
			}
		}
		return false
	}
	if matches(clean) {
		return true
	}
	dir := gobashfs.Dirname(clean)
	base := gobashfs.Basename(clean)
	parent, err := m.resolveDir(dir, MaxFollow)
	if err != nil {
		return false
	}
	return matches(gobashfs.Join(absPath(parent), base))
}

// ResetChanges enables mutation tracking and clears any previously recorded
// changes. Call after seeding initial files.
func (m *FS) ResetChanges() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.writtenPaths = make(map[string]struct{})
	m.deletedPaths = make(map[string]struct{})
}

// Changes returns sorted written and deleted file paths recorded since
// ResetChanges. When prefix is non-empty, only paths equal to prefix or under
// prefix+"/" are returned.
func (m *FS) Changes(prefix string) Changes {
	m.mu.RLock()
	defer m.mu.RUnlock()
	cleanPrefix := ""
	if prefix != "" {
		cleanPrefix = gobashfs.Clean(translateOpenName(prefix))
	}
	match := func(p string) bool {
		if cleanPrefix == "" || cleanPrefix == "/" {
			return true
		}
		return p == cleanPrefix || strings.HasPrefix(p, cleanPrefix+"/")
	}
	var out Changes
	for p := range m.writtenPaths {
		if match(p) {
			out.Written = append(out.Written, p)
		}
	}
	for p := range m.deletedPaths {
		if match(p) {
			out.Deleted = append(out.Deleted, p)
		}
	}
	slices.Sort(out.Written)
	slices.Sort(out.Deleted)
	return out
}

func (m *FS) markWrittenLocked(clean string) {
	if m.writtenPaths == nil {
		return
	}
	delete(m.deletedPaths, clean)
	m.writtenPaths[clean] = struct{}{}
}

func (m *FS) markDeletedLocked(clean string) {
	if m.writtenPaths == nil {
		return
	}
	delete(m.writtenPaths, clean)
	m.deletedPaths[clean] = struct{}{}
}

func (m *FS) walkTreeFilesLocked(n *node, p string, fn func(string)) {
	if m.writtenPaths == nil || n == nil {
		return
	}
	if n.kind != kindDir {
		fn(p)
		return
	}
	for name, child := range n.entries {
		childPath := p + "/" + name
		if p == "/" {
			childPath = "/" + name
		}
		m.walkTreeFilesLocked(child, childPath, fn)
	}
}

// Seed loads the given FileInit map into the FS, creating parent
// directories as needed. It is intended for use by the gobash New()
// constructor when honoring BashOptions.Files.
func (m *FS) Seed(files map[string]gobashfs.FileInit) error {
	for p, init := range files {
		if err := gobashfs.Validate(p); err != nil {
			return err
		}
		clean := gobashfs.Clean(p)
		if init.Dir {
			mode := init.Mode
			if mode == 0 {
				mode = 0o755
			}
			if err := m.MkdirAll(clean, mode); err != nil {
				return err
			}
			continue
		}
		// Ensure parent.
		if dir := gobashfs.Dirname(clean); dir != "." && dir != "/" {
			if err := m.MkdirAll(dir, 0o755); err != nil {
				return err
			}
		}
		mode := init.Mode
		if mode == 0 {
			mode = 0o644
		}
		if init.Symlink != "" {
			if err := m.Symlink(init.Symlink, clean); err != nil {
				return err
			}
			continue
		}
		if init.Lazy != nil {
			if err := m.installLazy(clean, init.Lazy, init.Size, mode); err != nil {
				return err
			}
			continue
		}
		if err := m.WriteFile(clean, init.Content, mode); err != nil {
			return err
		}
	}
	return nil
}

func (m *FS) installLazy(p string, lazy func(context.Context) ([]byte, error), size int64, mode os.FileMode) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	parent, name, err := m.lookupParent(p, true)
	if err != nil {
		return err
	}
	now := time.Now()
	n := &node{
		kind:   kindLazy,
		mode:   mode,
		mtime:  now,
		atime:  now,
		lazy:   lazy,
		size:   size,
		parent: parent,
		name:   name,
	}
	parent.entries[name] = n
	return nil
}

// ----------------------------------------------------------------------
// internal: name resolution
// ----------------------------------------------------------------------

// lookupParent returns the parent directory node for p and the leaf name.
// If create is true, missing intermediate dirs are NOT created — caller
// uses MkdirAll for that. The flag is here so we can distinguish "parent
// must exist" from "parent must exist OR be the root" cleanly.
func (m *FS) lookupParent(p string, _ bool) (*node, string, error) {
	clean := gobashfs.Clean(p)
	if clean == "/" {
		return nil, "", gobashfs.PathError("open", p, errors.New("operation on root"))
	}
	dir := gobashfs.Dirname(clean)
	base := gobashfs.Basename(clean)
	d, err := m.resolveDir(dir, MaxFollow)
	if err != nil {
		return nil, "", err
	}
	return d, base, nil
}

// MaxFollow caps symlink traversal at the FS layer. Matches fs.MaxSymlinkDepth.
const MaxFollow = gobashfs.MaxSymlinkDepth

// resolveDir resolves dir, following symlinks, and asserts the result is
// a directory.
func (m *FS) resolveDir(p string, maxHops int) (*node, error) {
	n, err := m.resolveNode(p, true, maxHops)
	if err != nil {
		return nil, err
	}
	if n.kind != kindDir {
		return nil, gobashfs.PathError("open", p, gobashfs.ErrNotDirectory)
	}
	return n, nil
}

// resolveNode walks the tree from the root, following symlinks if
// followFinal is true. It does not follow trailing symlinks when
// followFinal is false (Lstat / Readlink semantics).
func (m *FS) resolveNode(p string, followFinal bool, maxHops int) (*node, error) {
	if err := gobashfs.Validate(p); err != nil {
		return nil, gobashfs.PathError("open", p, err)
	}
	clean := gobashfs.Clean(p)
	parts := gobashfs.SplitParts(clean)
	cur := m.root
	for i, name := range parts {
		isLast := i == len(parts)-1
		if cur.kind != kindDir {
			return nil, gobashfs.PathError("open", p, gobashfs.ErrNotDirectory)
		}
		next, ok := cur.entries[name]
		if !ok {
			return nil, gobashfs.PathError("open", p, iofs.ErrNotExist)
		}
		// Follow symlinks unless this is the final component and
		// followFinal=false.
		if next.kind == kindSymlink && (!isLast || followFinal) {
			if maxHops <= 0 {
				return nil, gobashfs.PathError("open", p, gobashfs.ErrSymlinkLoop)
			}
			// Resolve target relative to the current directory (parent
			// of the symlink), not to root.
			target := next.target
			var targetPath string
			if strings.HasPrefix(target, "/") {
				targetPath = target
			} else {
				targetPath = gobashfs.Resolve(absPath(cur), target)
			}
			resolved, err := m.resolveNode(targetPath, true, maxHops-1)
			if err != nil {
				return nil, err
			}
			next = resolved
		}
		cur = next
	}
	return cur, nil
}

// absPath returns the cleaned absolute path of n.
func absPath(n *node) string {
	if n == nil {
		return "/"
	}
	parts := []string{}
	for cur := n; cur != cur.parent; cur = cur.parent {
		parts = append([]string{cur.name}, parts...)
	}
	if len(parts) == 0 {
		return "/"
	}
	return "/" + path.Join(parts...)
}

// ----------------------------------------------------------------------
// io/fs.FS / StatFS / ReadDirFS
// ----------------------------------------------------------------------

// Open implements iofs.FS. Read-only.
func (m *FS) Open(name string) (iofs.File, error) {
	f, err := m.OpenFile(translateOpenName(name), os.O_RDONLY, 0)
	if err != nil {
		return nil, err
	}
	return f, nil
}

// translateOpenName accepts both the io/fs.FS convention ("a/b" without
// leading slash) and our native absolute paths. Empty / "." → "/".
func translateOpenName(name string) string {
	if name == "" || name == "." {
		return "/"
	}
	if strings.HasPrefix(name, "/") {
		return name
	}
	return "/" + name
}

// Stat returns a FileInfo for the named entry, following symlinks.
func (m *FS) Stat(name string) (os.FileInfo, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	n, err := m.resolveNode(translateOpenName(name), true, MaxFollow)
	if err != nil {
		return nil, err
	}
	return newFileInfo(n), nil
}

// Lstat returns a FileInfo without following the final symlink.
func (m *FS) Lstat(name string) (os.FileInfo, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	n, err := m.resolveNode(translateOpenName(name), false, MaxFollow)
	if err != nil {
		return nil, err
	}
	return newFileInfo(n), nil
}

// ReadDir lists the entries in name (a directory). Result is sorted by
// name to match the io/fs.ReadDirFS contract.
func (m *FS) ReadDir(name string) ([]iofs.DirEntry, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	n, err := m.resolveDir(translateOpenName(name), MaxFollow)
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(n.entries))
	for k := range n.entries {
		names = append(names, k)
	}
	sort.Strings(names)
	out := make([]iofs.DirEntry, 0, len(names))
	for _, k := range names {
		out = append(out, iofs.FileInfoToDirEntry(newFileInfo(n.entries[k])))
	}
	return out, nil
}

// ----------------------------------------------------------------------
// Mutating ops
// ----------------------------------------------------------------------

// OpenFile opens or creates a file according to the standard POSIX flags.
func (m *FS) OpenFile(name string, flag int, perm os.FileMode) (gobashfs.File, error) {
	if err := gobashfs.Validate(name); err != nil {
		return nil, gobashfs.PathError("open", name, err)
	}
	clean := gobashfs.Clean(translateOpenName(name))
	m.mu.Lock()
	// Resolve under write lock so the create-or-open race is atomic.
	n, err := m.resolveNode(clean, true, MaxFollow)
	if err != nil && !errors.Is(err, iofs.ErrNotExist) {
		m.mu.Unlock()
		return nil, err
	}
	if err == nil && flag&os.O_EXCL != 0 && flag&os.O_CREATE != 0 {
		m.mu.Unlock()
		return nil, gobashfs.PathError("open", name, iofs.ErrExist)
	}
	created := false
	if errors.Is(err, iofs.ErrNotExist) {
		if flag&os.O_CREATE == 0 {
			m.mu.Unlock()
			return nil, gobashfs.PathError("open", name, iofs.ErrNotExist)
		}
		// Create new file node.
		parent, base, perr := m.lookupParent(clean, false)
		if perr != nil {
			m.mu.Unlock()
			return nil, perr
		}
		now := time.Now()
		n = &node{
			kind:    kindFile,
			mode:    perm & os.ModePerm,
			mtime:   now,
			atime:   now,
			content: &fileContent{},
			parent:  parent,
			name:    base,
		}
		parent.entries[base] = n
		created = true
	}
	truncWrite := flag&os.O_TRUNC != 0 && flag&(os.O_WRONLY|os.O_RDWR) != 0
	truncated := false
	if n.kind == kindLazy {
		if truncWrite {
			n.kind = kindFile
			n.content = &fileContent{}
			n.lazy = nil
			n.size = 0
			n.mtime = time.Now()
			truncated = true
		} else if err := m.materializeLazyLocked(n); err != nil {
			m.mu.Unlock()
			return nil, gobashfs.PathError("open", name, err)
		}
	} else if truncWrite && n.kind == kindFile {
		n.content.mu.Lock()
		oldLen := int64(len(n.content.data))
		n.content.data = n.content.data[:0]
		n.content.mu.Unlock()
		m.releaseBytesLocked(oldLen)
		n.mtime = time.Now()
		truncated = true
	}
	if n.kind == kindDir {
		// Opening a directory for reading is allowed (returns 0 bytes);
		// writing is not.
		if flag&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND) != 0 {
			m.mu.Unlock()
			return nil, gobashfs.PathError("open", name, gobashfs.ErrIsDirectory)
		}
		m.mu.Unlock()
		return &dirHandle{n: n}, nil
	}
	if created || truncated {
		m.markWrittenLocked(absPath(n))
	}
	m.mu.Unlock()
	h := &fileHandle{
		fs:     m,
		n:      n,
		flag:   flag,
		readOK: flag&(os.O_WRONLY) == 0,
		// Writable if O_WRONLY or O_RDWR set; O_RDONLY = 0 so &mask trick.
		writeOK: flag&(os.O_WRONLY|os.O_RDWR) != 0,
		append:  flag&os.O_APPEND != 0,
	}
	return h, nil
}

func (m *FS) isAttachedLocked(n *node) bool {
	for cur := n; cur != m.root; cur = cur.parent {
		if cur == nil || cur.parent == nil || cur.parent.entries[cur.name] != cur {
			return false
		}
	}
	return true
}

// materializeLazyLocked drops m.mu while calling n.lazy and re-acquires it
// before committing content. Returns iofs.ErrNotExist if n was unlinked
// while unlocked.
func (m *FS) materializeLazyLocked(n *node) error {
	if n.kind != kindLazy {
		return nil
	}
	lazyFn := n.lazy
	ctx := m.fsCtx
	m.mu.Unlock()
	data, err := lazyFn(ctx)
	m.mu.Lock()
	if err != nil {
		return err
	}
	if !m.isAttachedLocked(n) {
		return iofs.ErrNotExist
	}
	if n.kind != kindLazy {
		return nil
	}
	if err := m.reserveBytesLocked(int64(len(data))); err != nil {
		return err
	}
	n.kind = kindFile
	n.content = &fileContent{data: data}
	n.lazy = nil
	n.size = 0
	return nil
}

// Create is shorthand for OpenFile(name, O_WRONLY|O_CREATE|O_TRUNC, 0o644).
func (m *FS) Create(name string) (gobashfs.File, error) {
	return m.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
}

// Mkdir creates a single directory.
func (m *FS) Mkdir(name string, perm os.FileMode) error {
	if err := gobashfs.Validate(name); err != nil {
		return gobashfs.PathError("mkdir", name, err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	clean := gobashfs.Clean(translateOpenName(name))
	if clean == "/" {
		return gobashfs.PathError("mkdir", name, iofs.ErrExist)
	}
	parent, base, err := m.lookupParent(clean, false)
	if err != nil {
		return err
	}
	if _, ok := parent.entries[base]; ok {
		return gobashfs.PathError("mkdir", name, iofs.ErrExist)
	}
	now := time.Now()
	parent.entries[base] = &node{
		kind:    kindDir,
		mode:    perm & os.ModePerm,
		mtime:   now,
		atime:   now,
		parent:  parent,
		name:    base,
		entries: map[string]*node{},
	}
	return nil
}

// MkdirAll creates name and any missing parents.
func (m *FS) MkdirAll(name string, perm os.FileMode) error {
	if err := gobashfs.Validate(name); err != nil {
		return gobashfs.PathError("mkdir", name, err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	clean := gobashfs.Clean(translateOpenName(name))
	parts := gobashfs.SplitParts(clean)
	cur := m.root
	for _, p := range parts {
		next, ok := cur.entries[p]
		if !ok {
			now := time.Now()
			next = &node{
				kind:    kindDir,
				mode:    perm & os.ModePerm,
				mtime:   now,
				atime:   now,
				parent:  cur,
				name:    p,
				entries: map[string]*node{},
			}
			cur.entries[p] = next
		} else if next.kind != kindDir {
			return gobashfs.PathError("mkdir", name, gobashfs.ErrNotDirectory)
		}
		cur = next
	}
	return nil
}

// Remove deletes a single file or empty directory.
func (m *FS) Remove(name string) error {
	if err := gobashfs.Validate(name); err != nil {
		return gobashfs.PathError("remove", name, err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	clean := gobashfs.Clean(translateOpenName(name))
	if m.affectsProtectedLocked(clean, false) {
		return gobashfs.PathError("remove", name, ErrProtectedPath)
	}
	if clean == "/" {
		return gobashfs.PathError("remove", name, errors.New("cannot remove root"))
	}
	// Find without following the final symlink (matches POSIX unlink).
	n, err := m.resolveNode(clean, false, MaxFollow)
	if err != nil {
		return err
	}
	if n.kind == kindDir && len(n.entries) > 0 {
		return gobashfs.PathError("remove", name, errors.New("directory not empty"))
	}
	if n.kind != kindDir {
		m.markDeletedLocked(absPath(n))
	}
	delete(n.parent.entries, n.name)
	m.releaseTree(n)
	return nil
}

// RemoveAll deletes name and any descendants.
func (m *FS) RemoveAll(name string) error {
	if err := gobashfs.Validate(name); err != nil {
		return gobashfs.PathError("remove", name, err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	clean := gobashfs.Clean(translateOpenName(name))
	if m.affectsProtectedLocked(clean, true) {
		return gobashfs.PathError("remove", name, ErrProtectedPath)
	}
	if clean == "/" {
		for childName, child := range m.root.entries {
			m.walkTreeFilesLocked(child, "/"+childName, m.markDeletedLocked)
			m.releaseTree(child)
		}
		m.root.entries = map[string]*node{}
		return nil
	}
	n, err := m.resolveNode(clean, false, MaxFollow)
	if err != nil {
		if errors.Is(err, iofs.ErrNotExist) {
			return nil
		}
		return err
	}
	m.walkTreeFilesLocked(n, absPath(n), m.markDeletedLocked)
	delete(n.parent.entries, n.name)
	m.releaseTree(n)
	return nil
}

func (m *FS) releaseTree(n *node) {
	if n.kind == kindFile && n.content != nil {
		referenced := false
		var walk func(*node)
		walk = func(cur *node) {
			for _, child := range cur.entries {
				if child.kind == kindFile && child.content == n.content {
					referenced = true
				}
				if child.kind == kindDir {
					walk(child)
				}
			}
		}
		walk(m.root)
		if !referenced {
			n.content.mu.Lock()
			dataLen := int64(len(n.content.data))
			n.content.mu.Unlock()
			m.releaseBytesLocked(dataLen)
		}
	}
	if n.kind == kindDir {
		for _, child := range n.entries {
			m.releaseTree(child)
		}
	}
}

// Rename moves oldpath to newpath. Cross-directory renames are allowed.
func (m *FS) Rename(oldpath, newpath string) error {
	if err := gobashfs.Validate(oldpath); err != nil {
		return gobashfs.PathError("rename", oldpath, err)
	}
	if err := gobashfs.Validate(newpath); err != nil {
		return gobashfs.PathError("rename", newpath, err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	srcClean := gobashfs.Clean(translateOpenName(oldpath))
	dstClean := gobashfs.Clean(translateOpenName(newpath))
	if m.affectsProtectedLocked(srcClean, true) {
		return gobashfs.PathError("rename", oldpath, ErrProtectedPath)
	}
	if m.affectsProtectedLocked(dstClean, true) {
		return gobashfs.PathError("rename", newpath, ErrProtectedPath)
	}
	src, err := m.resolveNode(srcClean, false, MaxFollow)
	if err != nil {
		return err
	}
	dstParent, dstBase, err := m.lookupParent(dstClean, false)
	if err != nil {
		return err
	}
	oldAbs := absPath(src)
	// Detach from src parent.
	delete(src.parent.entries, src.name)
	// Replace dst if it exists.
	if dst := dstParent.entries[dstBase]; dst != nil {
		m.walkTreeFilesLocked(dst, absPath(dst), m.markDeletedLocked)
		m.releaseTree(dst)
	}
	src.parent = dstParent
	src.name = dstBase
	dstParent.entries[dstBase] = src
	newAbs := absPath(src)
	m.walkTreeFilesLocked(src, oldAbs, m.markDeletedLocked)
	m.walkTreeFilesLocked(src, newAbs, m.markWrittenLocked)
	return nil
}

// Symlink creates a symbolic link at linkpath pointing to target. The
// target string is stored verbatim; resolution happens at lookup time.
func (m *FS) Symlink(target, linkpath string) error {
	if err := gobashfs.Validate(linkpath); err != nil {
		return gobashfs.PathError("symlink", linkpath, err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	clean := gobashfs.Clean(translateOpenName(linkpath))
	parent, base, err := m.lookupParent(clean, false)
	if err != nil {
		return err
	}
	if _, ok := parent.entries[base]; ok {
		return gobashfs.PathError("symlink", linkpath, iofs.ErrExist)
	}
	now := time.Now()
	sym := &node{
		kind:   kindSymlink,
		mode:   0o777 | os.ModeSymlink,
		mtime:  now,
		atime:  now,
		target: target,
		parent: parent,
		name:   base,
	}
	parent.entries[base] = sym
	m.markWrittenLocked(absPath(sym))
	return nil
}

// Link creates a hard link at newpath pointing to the same content as
// oldpath. The two paths thereafter share the same content slice (writes
// through either become visible at the other).
func (m *FS) Link(oldpath, newpath string) error {
	if err := gobashfs.Validate(oldpath); err != nil {
		return gobashfs.PathError("link", oldpath, err)
	}
	if err := gobashfs.Validate(newpath); err != nil {
		return gobashfs.PathError("link", newpath, err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	src, err := m.resolveNode(gobashfs.Clean(translateOpenName(oldpath)), true, MaxFollow)
	if err != nil {
		return err
	}
	if src.kind == kindDir {
		return gobashfs.PathError("link", oldpath, gobashfs.ErrIsDirectory)
	}
	if src.kind == kindLazy {
		if err := m.materializeLazyLocked(src); err != nil {
			return gobashfs.PathError("link", oldpath, err)
		}
	}
	parent, base, err := m.lookupParent(gobashfs.Clean(translateOpenName(newpath)), false)
	if err != nil {
		return err
	}
	if _, ok := parent.entries[base]; ok {
		return gobashfs.PathError("link", newpath, iofs.ErrExist)
	}
	now := time.Now()
	linked := &node{
		kind:    kindFile,
		mode:    src.mode,
		mtime:   now,
		atime:   now,
		content: src.content, // shared
		parent:  parent,
		name:    base,
	}
	parent.entries[base] = linked
	m.markWrittenLocked(absPath(linked))
	return nil
}

// Readlink returns the literal target of a symlink at name.
func (m *FS) Readlink(name string) (string, error) {
	if err := gobashfs.Validate(name); err != nil {
		return "", gobashfs.PathError("readlink", name, err)
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	n, err := m.resolveNode(gobashfs.Clean(translateOpenName(name)), false, MaxFollow)
	if err != nil {
		return "", err
	}
	if n.kind != kindSymlink {
		return "", gobashfs.PathError("readlink", name, errors.New("not a symlink"))
	}
	return n.target, nil
}

// Realpath canonicalizes name: cleans the path, follows symlinks, and
// returns the absolute path to the underlying object. It is *not* an
// existence check by itself, but a non-existent path returns ErrNotExist.
func (m *FS) Realpath(name string) (string, error) {
	if err := gobashfs.Validate(name); err != nil {
		return "", gobashfs.PathError("realpath", name, err)
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	n, err := m.resolveNode(gobashfs.Clean(translateOpenName(name)), true, MaxFollow)
	if err != nil {
		return "", err
	}
	return absPath(n), nil
}

// Chmod updates the permissions of name (following symlinks).
func (m *FS) Chmod(name string, mode os.FileMode) error {
	if err := gobashfs.Validate(name); err != nil {
		return gobashfs.PathError("chmod", name, err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	n, err := m.resolveNode(gobashfs.Clean(translateOpenName(name)), true, MaxFollow)
	if err != nil {
		return err
	}
	n.mode = (n.mode &^ os.ModePerm) | (mode & os.ModePerm)
	return nil
}

// Chtimes updates atime/mtime on name.
func (m *FS) Chtimes(name string, atime, mtime time.Time) error {
	if err := gobashfs.Validate(name); err != nil {
		return gobashfs.PathError("chtimes", name, err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	n, err := m.resolveNode(gobashfs.Clean(translateOpenName(name)), true, MaxFollow)
	if err != nil {
		return err
	}
	n.atime = atime
	n.mtime = mtime
	return nil
}

// ReadFile reads the entire contents of name into memory.
func (m *FS) ReadFile(name string) ([]byte, error) {
	f, err := m.OpenFile(name, os.O_RDONLY, 0)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	if fi, _ := f.Stat(); fi != nil && fi.IsDir() {
		return nil, gobashfs.PathError("read", name, gobashfs.ErrIsDirectory)
	}
	return io.ReadAll(f)
}

// WriteFile writes data to name, creating or truncating as needed.
func (m *FS) WriteFile(name string, data []byte, perm os.FileMode) error {
	f, err := m.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, perm)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// AppendFile appends data to name, creating it if necessary.
func (m *FS) AppendFile(name string, data []byte, perm os.FileMode) error {
	f, err := m.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_APPEND, perm)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// AllPaths returns every regular file path in the FS. Used by glob
// expansion's getAllPaths in Phase 6.
func (m *FS) AllPaths() []string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var out []string
	var walk func(n *node, prefix string)
	walk = func(n *node, prefix string) {
		for _, name := range sortedKeys(n.entries) {
			child := n.entries[name]
			p := prefix + "/" + name
			if prefix == "/" {
				p = "/" + name
			}
			switch child.kind {
			case kindFile, kindLazy:
				out = append(out, p)
			case kindDir:
				walk(child, p)
			}
		}
	}
	walk(m.root, "/")
	return out
}

func sortedKeys(m map[string]*node) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// ----------------------------------------------------------------------
// FileInfo / DirEntry
// ----------------------------------------------------------------------

type fileInfo struct {
	name  string
	size  int64
	mode  os.FileMode
	mtime time.Time
	isDir bool
}

func newFileInfo(n *node) os.FileInfo {
	fi := fileInfo{
		name:  n.name,
		mode:  n.mode,
		mtime: n.mtime,
		isDir: n.kind == kindDir,
	}
	if fi.name == "" {
		fi.name = "/"
	}
	switch n.kind {
	case kindFile:
		if n.content != nil {
			n.content.mu.Lock()
			fi.size = int64(len(n.content.data))
			n.content.mu.Unlock()
		}
	case kindDir:
		fi.mode |= os.ModeDir
	case kindSymlink:
		fi.size = int64(len(n.target))
		fi.mode |= os.ModeSymlink
	case kindLazy:
		fi.size = n.size
	}
	return fi
}

func (f fileInfo) Name() string       { return f.name }
func (f fileInfo) Size() int64        { return f.size }
func (f fileInfo) Mode() os.FileMode  { return f.mode }
func (f fileInfo) ModTime() time.Time { return f.mtime }
func (f fileInfo) IsDir() bool        { return f.isDir }
func (f fileInfo) Sys() any           { return nil }

// ----------------------------------------------------------------------
// File handles
// ----------------------------------------------------------------------

type fileHandle struct {
	fs      *FS
	n       *node
	flag    int
	readOK  bool
	writeOK bool
	append  bool
	pos     int64
	closed  bool
	mu      sync.Mutex
}

func (f *fileHandle) Stat() (os.FileInfo, error) {
	return newFileInfo(f.n), nil
}

func (f *fileHandle) Read(p []byte) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return 0, iofs.ErrClosed
	}
	if !f.readOK {
		return 0, errors.New("file not open for read")
	}
	f.n.content.mu.Lock()
	data := f.n.content.data
	f.n.content.mu.Unlock()
	if f.pos >= int64(len(data)) {
		return 0, io.EOF
	}
	n := copy(p, data[f.pos:])
	f.pos += int64(n)
	return n, nil
}

func (f *fileHandle) Write(p []byte) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return 0, iofs.ErrClosed
	}
	if !f.writeOK {
		return 0, errors.New("file not open for write")
	}
	// Lock order is FS then content everywhere: tree/accounting operations
	// already hold fs.mu before inspecting content, so taking content first
	// here would deadlock against OpenFile/Remove/Truncate.
	f.fs.mu.Lock()
	defer f.fs.mu.Unlock()
	f.n.content.mu.Lock()
	defer f.n.content.mu.Unlock()
	if f.append {
		f.pos = int64(len(f.n.content.data))
	}
	end := f.pos + int64(len(p))
	oldLen := int64(len(f.n.content.data))
	if end > oldLen {
		if err := f.fs.reserveBytesLocked(end - oldLen); err != nil {
			return 0, err
		}
		grow := make([]byte, end)
		copy(grow, f.n.content.data)
		f.n.content.data = grow
	}
	n := copy(f.n.content.data[f.pos:], p)
	f.pos += int64(n)
	f.n.mtime = time.Now()
	f.fs.markWrittenLocked(absPath(f.n))
	return n, nil
}

func (f *fileHandle) Seek(offset int64, whence int) (int64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return 0, iofs.ErrClosed
	}
	f.n.content.mu.Lock()
	size := int64(len(f.n.content.data))
	f.n.content.mu.Unlock()
	var np int64
	switch whence {
	case io.SeekStart:
		np = offset
	case io.SeekCurrent:
		np = f.pos + offset
	case io.SeekEnd:
		np = size + offset
	default:
		return 0, fmt.Errorf("invalid whence %d", whence)
	}
	if np < 0 {
		return 0, errors.New("negative seek")
	}
	f.pos = np
	return np, nil
}

func (f *fileHandle) Truncate(size int64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return iofs.ErrClosed
	}
	if !f.writeOK {
		return errors.New("file not open for write")
	}
	// Keep the same fs.mu -> content.mu order as OpenFile and Write.
	f.fs.mu.Lock()
	defer f.fs.mu.Unlock()
	f.n.content.mu.Lock()
	defer f.n.content.mu.Unlock()
	if size < 0 {
		return errors.New("negative size")
	}
	cur := int64(len(f.n.content.data))
	if size < cur {
		f.fs.releaseBytesLocked(cur - size)
		f.n.content.data = f.n.content.data[:size]
	} else if size > cur {
		if err := f.fs.reserveBytesLocked(size - cur); err != nil {
			return err
		}
		grow := make([]byte, size)
		copy(grow, f.n.content.data)
		f.n.content.data = grow
	}
	f.n.mtime = time.Now()
	f.fs.markWrittenLocked(absPath(f.n))
	return nil
}

func (f *fileHandle) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return iofs.ErrClosed
	}
	f.closed = true
	return nil
}

// dirHandle is the read-only handle returned by Open on a directory.
type dirHandle struct {
	n      *node
	pos    int
	closed bool
}

func (d *dirHandle) Stat() (os.FileInfo, error) { return newFileInfo(d.n), nil }
func (d *dirHandle) Read(_ []byte) (int, error) {
	return 0, gobashfs.PathError("read", d.n.name, gobashfs.ErrIsDirectory)
}
func (d *dirHandle) Write(_ []byte) (int, error) {
	return 0, gobashfs.PathError("write", d.n.name, gobashfs.ErrIsDirectory)
}
func (d *dirHandle) Seek(int64, int) (int64, error) { return 0, errors.New("seek on dir") }
func (d *dirHandle) Truncate(int64) error           { return gobashfs.ErrIsDirectory }
func (d *dirHandle) Close() error {
	if d.closed {
		return iofs.ErrClosed
	}
	d.closed = true
	return nil
}

// ReadDir on a dirHandle implements iofs.ReadDirFile.
func (d *dirHandle) ReadDir(n int) ([]iofs.DirEntry, error) {
	names := make([]string, 0, len(d.n.entries))
	for k := range d.n.entries {
		names = append(names, k)
	}
	sort.Strings(names)
	if d.pos >= len(names) {
		if n <= 0 {
			return nil, nil
		}
		return nil, io.EOF
	}
	end := len(names)
	if n > 0 && d.pos+n < end {
		end = d.pos + n
	}
	out := make([]iofs.DirEntry, 0, end-d.pos)
	for _, name := range names[d.pos:end] {
		out = append(out, iofs.FileInfoToDirEntry(newFileInfo(d.n.entries[name])))
	}
	d.pos = end
	return out, nil
}
