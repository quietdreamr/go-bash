package memfs

import (
	"context"
	"errors"
	iofs "io/fs"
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
