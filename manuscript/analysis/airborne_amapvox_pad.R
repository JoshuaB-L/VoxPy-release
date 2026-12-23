#!/usr/bin/env Rscript
# PAD of an AMAPVox voxel space, computed by AMAPVox's own R function with the settings of
# the Zenodo record 10.5281/zenodo.18608872 (Amapvox_createPAD_export-csv.R):
#   plantAreaDensity(lad = "uniform", variable.name = "transmittance", pad.max = 10, pulse.min = 100)
#
# Two columns are written per voxel:
#   pad_as_published       the call exactly as the record makes it.  plantAreaDensity hands the
#                          voxel file's angleMean (degrees) to computeG(), which takes radians,
#                          so G is evaluated at the wrong angle (AMAPVox R 2.2.1).
#   pad_angle_in_radians   the same call after converting angleMean to radians.
#
# Run: Rscript manuscript/analysis/airborne_amapvox_pad.R <space.vox> <out.csv>
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
suppressMessages({library(AMAPVox); library(data.table)})

pad_of <- function(space) {
  plantAreaDensity(space, lad = "uniform", variable.name = "transmittance",
                   pad.max = 10, pulse.min = 100)$pad_transmittance
}

space <- readVoxelSpace(args[1])
stopifnot(max(space@data$angleMean, na.rm = TRUE) > pi)   # the file holds degrees
out <- space@data[, list(i, j, k)]
out$pad_as_published <- pad_of(space)
space@data$angleMean <- space@data$angleMean * pi / 180
out$pad_angle_in_radians <- pad_of(space)
fwrite(out, args[2])
cat("AMAPVox R", as.character(packageVersion("AMAPVox")), ":", nrow(out), "voxels written to", args[2], "\n")
