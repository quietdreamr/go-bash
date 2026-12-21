package memfs

import (
	"context"
	"errors"
	iofs "io/fs"
	"math"
	"os"
	"slices"
	"sync"
	"testing"

	gobashfs "github.com/mark3labs/go-bash/fs"
)

func TestLazySizeContextAndTruncate(t *testing.T) {
	t.Parallel()

	type ctxKey struct{}
	ctx := context.WithValue(t.Context(), ctxKey{}, "ok")

	m := New()
	m.SetContext(ctx)

	var aCalls, bCalls int
	err := m.Seed(map[string]gobashfs.FileInit{
		"/workspace/a.txt": {
			Size: 5,
			Lazy: func(c context.Context) ([]byte, error) {
				aCalls++
				if c.Value(ctxKey{}) != "ok" {
					return nil, errors.New("missing context")
				}
				return []byte("hello"), nil
			},
		},
		"/workspace/b.txt": {
			Size: 10,
			Lazy: func(context.Context) ([]byte, error) {
				bCalls++
				return []byte("0123456789"), nil
			},
		},
	})
	if err != nil {
		t.Fatalf("Seed: %v", err)
	}

	fi, err := m.Stat("/workspace/a.txt")
	if err != nil {
		t.Fatalf("Stat: %v", err)
	}
	if fi.Size() != 5 {
		t.Fatalf("Stat size = %d, want 5", fi.Size())
	}
	if aCalls != 0 {
		t.Fatalf("Stat triggered lazy load: %d", aCalls)
	}

	data, err := m.ReadFile("/workspace/a.txt")
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if string(data) != "hello" || aCalls != 1 {
		t.Fatalf("ReadFile = %q (calls=%d)", data, aCalls)
	}

	if err := m.WriteFile("/workspace/b.txt", []byte("new"), 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	if bCalls != 0 {
		t.Fatalf("O_TRUNC WriteFile invoked lazy loader %d times", bCalls)
	}
	data, err = m.ReadFile("/workspace/b.txt")
	if err != nil {
		t.Fatalf("ReadFile b: %v", err)
	}
	if string(data) != "new" {
		t.Fatalf("ReadFile b = %q, want %q", data, "new")
	}
}

func TestLazyMaterializeRaceWithRemove(t *testing.T) {
	t.Parallel()

	m := New()
	started := make(chan struct{})
	release := make(chan struct{})

	err := m.Seed(map[string]gobashfs.FileInit{
		"/a.txt": {
			Size: 5,
			Lazy: func(context.Context) ([]byte, error) {
				close(started)
				<-release
				return []byte("hello"), nil
			},
		},
	})
	if err != nil {
		t.Fatalf("Seed: %v", err)
	}

	errCh := make(chan error, 1)
	go func() {
		_, rerr := m.ReadFile("/a.txt")
		errCh <- rerr
	}()

	<-started
	if err := m.Remove("/a.txt"); err != nil {
		t.Fatalf("Remove: %v", err)
	}
	close(release)

	if err := <-errCh; !errors.Is(err, iofs.ErrNotExist) {
		t.Fatalf("ReadFile err = %v, want ErrNotExist", err)
	}
	if m.usedBytes != 0 {
		t.Fatalf("usedBytes = %d, want 0 (leaked bytes from unlinked lazy node)", m.usedBytes)
	}
}

func TestSharedByteBudget(t *testing.T) {
	t.Parallel()

	if _, err := NewByteBudget(-1); err == nil {
		t.Fatal("NewByteBudget(-1) succeeded, want error")
	}

	budget, err := NewByteBudget(10)
	if err != nil {
		t.Fatalf("NewByteBudget: %v", err)
	}

	if err := budget.Reserve(math.MaxInt64); !errors.Is(err, ErrByteBudgetExceeded) {
		t.Fatalf("Reserve(MaxInt64) err = %v, want ErrByteBudgetExceeded", err)
	}
	budget.Release(100)
	if budget.Used() != 0 {
		t.Fatalf("budget.Used() after over-release = %d, want 0", budget.Used())
	}

	m1 := New()
	if err := m1.SetSharedBudget(budget); err != nil {
		t.Fatalf("SetSharedBudget m1: %v", err)
	}
	m2 := New()
	if err := m2.SetSharedBudget(budget); err != nil {
		t.Fatalf("SetSharedBudget m2: %v", err)
	}

	if err := m1.WriteFile("/a", []byte("123456"), 0o644); err != nil {
		t.Fatalf("WriteFile m1: %v", err)
	}
	if budget.Used() != 6 {
		t.Fatalf("budget.Used() = %d, want 6", budget.Used())
	}

	// Switching to a budget that cannot fit current usage must preserve old budget.
	tiny, err := NewByteBudget(3)
	if err != nil {
		t.Fatalf("NewByteBudget tiny: %v", err)
	}
	if err := m1.SetSharedBudget(tiny); !errors.Is(err, ErrByteBudgetExceeded) {
		t.Fatalf("SetSharedBudget(tiny) err = %v, want ErrByteBudgetExceeded", err)
	}
	if budget.Used() != 6 || tiny.Used() != 0 {
		t.Fatalf("budgets after failed switch: old=%d new=%d, want 6 and 0", budget.Used(), tiny.Used())
	}

	if err := m2.WriteFile("/b", []byte("12345"), 0o644); !errors.Is(err, ErrByteBudgetExceeded) {
		t.Fatalf("WriteFile m2 err = %v, want ErrByteBudgetExceeded", err)
	}

	if err := m1.Remove("/a"); err != nil {
		t.Fatalf("Remove: %v", err)
	}
	if budget.Used() != 0 {
		t.Fatalf("budget.Used() after Remove = %d, want 0", budget.Used())
	}

	if err := m2.WriteFile("/b", []byte("12345"), 0o644); err != nil {
		t.Fatalf("WriteFile m2 after release: %v", err)
	}
	if err := m2.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if budget.Used() != 0 {
		t.Fatalf("budget.Used() after Close = %d, want 0", budget.Used())
	}
	if _, err := m2.Stat("/b"); !errors.Is(err, iofs.ErrNotExist) {
		t.Fatalf("Stat after Close err = %v, want ErrNotExist", err)
	}
}

func TestByteBudgetConcurrent(t *testing.T) {
	t.Parallel()

	budget, err := NewByteBudget(100)
	if err != nil {
		t.Fatalf("NewByteBudget: %v", err)
	}

	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 100 {
				if err := budget.Reserve(25); err == nil {
					budget.Release(25)
				}
			}
		})
	}
	wg.Wait()
	if budget.Used() != 0 {
		t.Fatalf("budget.Used() = %d, want 0", budget.Used())
	}
}

func TestProtectedPaths(t *testing.T) {
	t.Parallel()

	m := New()
	if err := m.MkdirAll("/workspace/nested", 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := m.MkdirAll("/tmp", 0o755); err != nil {
		t.Fatalf("MkdirAll /tmp: %v", err)
	}
	m.SetProtectedPaths("/workspace/nested")

	// Direct operations on protected path.
	if err := m.Remove("/workspace/nested"); !errors.Is(err, ErrProtectedPath) {
		t.Fatalf("Remove /workspace/nested err = %v, want ErrProtectedPath", err)
	}
	if err := m.Rename("/workspace/nested", "/tmp/x"); !errors.Is(err, ErrProtectedPath) {
		t.Fatalf("Rename /workspace/nested err = %v, want ErrProtectedPath", err)
	}
	if err := m.Rename("/tmp", "/workspace/nested"); !errors.Is(err, ErrProtectedPath) {
		t.Fatalf("Rename onto /workspace/nested err = %v, want ErrProtectedPath", err)
	}

	// Ancestor operations must also be blocked.
	if err := m.RemoveAll("/workspace"); !errors.Is(err, ErrProtectedPath) {
		t.Fatalf("RemoveAll ancestor /workspace err = %v, want ErrProtectedPath", err)
	}
	if err := m.RemoveAll("/"); !errors.Is(err, ErrProtectedPath) {
		t.Fatalf("RemoveAll / with nested protected path err = %v, want ErrProtectedPath", err)
	}
	if err := m.Rename("/workspace", "/tmp/moved"); !errors.Is(err, ErrProtectedPath) {
		t.Fatalf("Rename ancestor /workspace err = %v, want ErrProtectedPath", err)
	}

	// Parent symlink traversal must not bypass protection.
	if err := m.Symlink("/", "/tmp/root"); err != nil {
		t.Fatalf("Symlink /tmp/root: %v", err)
	}
	if err := m.RemoveAll("/tmp/root/workspace"); !errors.Is(err, ErrProtectedPath) {
		t.Fatalf("RemoveAll via parent symlink err = %v, want ErrProtectedPath", err)
	}

	// Removing a symlink pointing to a protected path removes only the symlink.
	if err := m.Symlink("/workspace/nested", "/tmp/ws"); err != nil {
		t.Fatalf("Symlink /tmp/ws: %v", err)
	}
	if err := m.Remove("/tmp/ws"); err != nil {
		t.Fatalf("Remove symlink to protected path err = %v", err)
	}

	// SetProtectedPaths replaces previous set; empty clears protection.
	m.SetProtectedPaths()
	if err := m.Remove("/workspace/nested"); err != nil {
		t.Fatalf("Remove after clearing protection err = %v", err)
	}
}

func TestChangeTracking(t *testing.T) {
	t.Parallel()

	m := New()
	err := m.Seed(map[string]gobashfs.FileInit{
		"/workspace/a.txt": {Content: []byte("a")},
		"/workspace/b.txt": {Content: []byte("b")},
		"/workspace/c.txt": {Content: []byte("c")},
		"/workspace/r.txt": {Content: []byte("r")},
	})
	if err != nil {
		t.Fatalf("Seed: %v", err)
	}
	m.ResetChanges()

	// Empty dir and /tmp writes should not show up under /workspace.
	if err := m.MkdirAll("/workspace/empty", 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := m.MkdirAll("/tmp", 0o755); err != nil {
		t.Fatalf("MkdirAll /tmp: %v", err)
	}
	if err := m.WriteFile("/tmp/scratch", []byte("x"), 0o644); err != nil {
		t.Fatalf("WriteFile /tmp: %v", err)
	}

	// Opening an existing file O_RDWR without writing must not mark it written.
	rf, err := m.OpenFile("/workspace/r.txt", os.O_RDWR, 0o644)
	if err != nil {
		t.Fatalf("OpenFile O_RDWR: %v", err)
	}
	_ = rf.Close()

	if ch := m.Changes("/workspace"); len(ch.Written) != 0 || len(ch.Deleted) != 0 {
		t.Fatalf("unexpected changes: %+v", ch)
	}

	// Edit a.txt, delete b.txt, rename c.txt -> d.txt, create e.txt.
	f, err := m.OpenFile("/workspace/a.txt", os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		t.Fatalf("OpenFile: %v", err)
	}
	if _, err := f.Write([]byte("2")); err != nil {
		t.Fatalf("Write: %v", err)
	}
	_ = f.Close()

	if err := m.Remove("/workspace/b.txt"); err != nil {
		t.Fatalf("Remove: %v", err)
	}
	if err := m.Rename("/workspace/c.txt", "/workspace/d.txt"); err != nil {
		t.Fatalf("Rename: %v", err)
	}
	if err := m.WriteFile("/workspace/e.txt", []byte("e"), 0o644); err != nil {
		t.Fatalf("WriteFile e: %v", err)
	}

	got := m.Changes("/workspace")
	wantWritten := []string{"/workspace/a.txt", "/workspace/d.txt", "/workspace/e.txt"}
	wantDeleted := []string{"/workspace/b.txt", "/workspace/c.txt"}
	if !slices.Equal(got.Written, wantWritten) {
		t.Fatalf("Written = %v, want %v", got.Written, wantWritten)
	}
	if !slices.Equal(got.Deleted, wantDeleted) {
		t.Fatalf("Deleted = %v, want %v", got.Deleted, wantDeleted)
	}
}
