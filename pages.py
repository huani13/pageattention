"""The pages of the KV cache: which are free, and which hold a prefix that can be reused.

With caching, a full page keeps its content after its request is done, until the page is
needed for something else. A new request that starts with the same tokens takes those pages
instead of computing them again. Several requests can use a page at once: full pages are
never written to again.

A page is only the same if everything before it is too, so a page is looked up by its tokens
and the page before it. That page is named by a number that is never given out twice, and
not by its index, which gets a new meaning when the page is reused.
"""

from collections import OrderedDict
from itertools import count


class PagePool:
    ROOT = 0  # stands for the page before the first one

    def __init__(self, num_pages, page_size, caching):
        self.page_size = page_size
        self.caching = caching
        self.free = OrderedDict.fromkeys(range(num_pages))  # next to be reused first
        self.users = [0] * num_pages
        self.cached = {}  # (name of the page before, tokens) -> (page, its name)
        self.key_of = {}  # page -> its key in cached
        self.names = count(1)

    def match(self, tokens):
        """The cached pages that tokens start with, and the name of the last one.

        At least one token is left over, because the model needs an input to predict from.
        """
        pages, name, S = [], self.ROOT, self.page_size
        if self.caching:
            for end in range(S, len(tokens), S):
                entry = self.cached.get((name, tuple(tokens[end - S : end])))
                if entry is None:
                    break
                page, name = entry
                pages.append(page)
        return pages, name

    def share(self, page, name, tokens):
        """Offer a full page to others. name: of the page before it. Returns the page's own."""
        key = name, tuple(tokens)
        if key not in self.cached:  # or two requests computed the same page
            self.cached[key] = page, next(self.names)
            self.key_of[page] = key
        return self.cached[key][1]

    def take(self, pages):
        """Use pages that match returned."""
        for page in pages:
            if self.users[page] == 0:
                del self.free[page]
            self.users[page] += 1

    def allocate(self):
        """A page to write to. Forgets what it held."""
        page, _ = self.free.popitem(last=False)
        if page in self.key_of:
            del self.cached[self.key_of.pop(page)]
        self.users[page] = 1
        return page

    def release(self, pages):
        # From the end: a page is of no use once the one before it is gone.
        for page in reversed(pages):
            self.users[page] -= 1
            if self.users[page] == 0:
                self.free[page] = None
                if page not in self.key_of:  # nothing to keep, so reuse it first
                    self.free.move_to_end(page, last=False)
