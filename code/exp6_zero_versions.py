"""Experiment 6 - what are the songs at popularity 0?

A song released under several track_ids (single, album, compilation, remaster)
appears once per release. Spotify's popularity tends to sit on one main
release, so the other copies can score 0. This counts how many zeros are a
second release of a song that is popular elsewhere in the data.
"""
import json
import core


def main():
    d = core.load()
    z = d.popularity == 0
    n_ids = d.groupby('song_id').track_id.transform('nunique')
    best = d.groupby('song_id').popularity.transform('max')
    other_version_popular = z & (best > 0)
    out = dict(
        zero_rows=int(z.sum()),
        zero_rows_with_a_popular_other_version=int(other_version_popular.sum()),
        share_of_zeros=float(other_version_popular.sum() / z.sum()),
        median_popularity_of_that_other_version=float(best[other_version_popular].median()),
        zero_share_multi_release_songs=float(z[n_ids > 1].mean()),
        zero_share_single_release_songs=float(z[n_ids == 1].mean()),
        songs_with_more_than_one_track_id=int((d.groupby('song_id').track_id.nunique() > 1).sum()),
        rows_in_those_songs=int((n_ids > 1).sum()),
    )
    print(json.dumps(out, indent=2))
    json.dump(out, open('exp6_zero_versions.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
