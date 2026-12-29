# Describe a picture in words

```sh
bin/cw run image.analyze.caption photo.jpg -o caption.txt
bin/cw run image.analyze.caption photos/*.jpg --length short -o captions/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

`--length` sets how much is said:

- `sentence` (the default) names the main subject: "A red motorcycle parked in a garage next to a shelf."
- `short` adds the setting in a sentence or two. This is often the best start for alt text.
- `paragraph` describes the picture in detail.

Read a caption before you publish it. The model can name things that are not in the picture, and the longer the caption, the more often that happens. It does not know who a person is, what a picture is for, or what matters about it to your readers. Captions are in English.

To get the exact words in a screenshot or scan, use `image.analyze.text` instead.

Setup downloads about 470 MB for captions once. After that it works offline, on the processor. A caption takes a few seconds.
