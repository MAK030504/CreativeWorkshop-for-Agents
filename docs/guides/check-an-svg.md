# Check an SVG for errors

Before sending a logo to a client or putting an icon on a website, check that the file is sound.

```sh
bin/cw run vector.svg.validate logo.svg -o report.json
```

On Windows use `bin\cw.cmd`. The report says whether the file is `valid`, counts the
errors and warnings, and lists each one under `findings` with its line, column and the
code around it. It finds broken markup, a missing `xmlns`, unknown elements, misspelled
attributes, duplicate IDs and bad path data. A file with errors still gives a report, so
a script should read `valid`.

- It does not check colours and styles such as `fill="bluue"`, or links to an ID that does not exist.
- Private data that a drawing program left in the file can count as an error, even though
  browsers ignore it. Data from Inkscape gives a warning only, and `vector.svg.optimize` removes what Adobe Illustrator adds.
- Unpack a compressed SVGZ file first.
