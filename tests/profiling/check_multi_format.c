/*
 * Copyright (c) 2026      Stony Brook University.  All rights reserved.
 */

/*
 * Checks that a PaRSEC binary trace and an OTF2 archive written by the same
 * run hold the same, non zero, number of events.
 *
 * usage: check_multi_format <file.prof> <archive.otf2>
 */

#include "parsec/parsec_config.h"
#undef PARSEC_HAVE_MPI

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#include <otf2/otf2.h>

#include "parsec/profiling.h"
#include "parsec/parsec_binary_profile.h"
#include "dbpreader.h"

static int64_t count_binary_events(char *filename)
{
    dbp_multifile_reader_t *dbp;
    dbp_file_t *file;
    int64_t count = 0;

    dbp = dbp_reader_open_files(1, &filename);
    if( NULL == dbp || 1 != dbp_reader_nb_files(dbp) ) {
        fprintf(stderr, "%s: unable to read the binary trace\n", filename);
        return -1;
    }
    file = dbp_reader_get_file(dbp, 0);
    for( int t = 0; t < dbp_file_nb_threads(file); t++ ) {
        dbp_event_iterator_t *it = dbp_iterator_new_from_thread(dbp_file_get_thread(file, t));
        for( const dbp_event_t *e = dbp_iterator_first(it); NULL != e; e = dbp_iterator_next(it) ) {
            count++;
        }
        dbp_iterator_delete(it);
    }
    dbp_reader_close_files(dbp);
    return count;
}

typedef struct {
    uint64_t *ids;
    uint64_t  nb;
    uint64_t  size;
} locations_t;

static OTF2_CallbackCode location_cb(void *user_data, OTF2_LocationRef self,
                                     OTF2_StringRef name, OTF2_LocationType type,
                                     uint64_t nb_events, OTF2_LocationGroupRef group)
{
    locations_t *locs = (locations_t*)user_data;
    (void)name; (void)type; (void)nb_events; (void)group;
    if( locs->nb == locs->size ) {
        locs->size = (0 == locs->size) ? 16 : 2 * locs->size;
        locs->ids = (uint64_t*)realloc(locs->ids, locs->size * sizeof(uint64_t));
    }
    locs->ids[locs->nb++] = self;
    return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CallbackCode enter_cb(OTF2_LocationRef location, OTF2_TimeStamp time,
                                  uint64_t position, void *user_data,
                                  OTF2_AttributeList *attributes, OTF2_RegionRef region)
{
    (void)location; (void)time; (void)position; (void)attributes; (void)region;
    (*(int64_t*)user_data)++;
    return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CallbackCode leave_cb(OTF2_LocationRef location, OTF2_TimeStamp time,
                                  uint64_t position, void *user_data,
                                  OTF2_AttributeList *attributes, OTF2_RegionRef region)
{
    (void)location; (void)time; (void)position; (void)attributes; (void)region;
    (*(int64_t*)user_data)++;
    return OTF2_CALLBACK_SUCCESS;
}

static int64_t count_otf2_events(const char *anchor)
{
    OTF2_Reader *reader;
    OTF2_GlobalDefReader *gdr;
    OTF2_GlobalDefReaderCallbacks *gdcb;
    OTF2_EvtReaderCallbacks *ecb;
    locations_t locs = { NULL, 0, 0 };
    uint64_t nb;
    int64_t count = 0;

    reader = OTF2_Reader_Open(anchor);
    if( NULL == reader ) {
        fprintf(stderr, "%s: unable to open the OTF2 archive\n", anchor);
        return -1;
    }
    OTF2_Reader_SetSerialCollectiveCallbacks(reader);

    gdr = OTF2_Reader_GetGlobalDefReader(reader);
    gdcb = OTF2_GlobalDefReaderCallbacks_New();
    OTF2_GlobalDefReaderCallbacks_SetLocationCallback(gdcb, location_cb);
    OTF2_Reader_RegisterGlobalDefCallbacks(reader, gdr, gdcb, &locs);
    OTF2_GlobalDefReaderCallbacks_Delete(gdcb);
    OTF2_Reader_ReadAllGlobalDefinitions(reader, gdr, &nb);
    OTF2_Reader_CloseGlobalDefReader(reader, gdr);

    for( uint64_t l = 0; l < locs.nb; l++ ) {
        OTF2_Reader_SelectLocation(reader, locs.ids[l]);
    }
    OTF2_Reader_OpenDefFiles(reader);
    OTF2_Reader_OpenEvtFiles(reader);
    ecb = OTF2_EvtReaderCallbacks_New();
    OTF2_EvtReaderCallbacks_SetEnterCallback(ecb, enter_cb);
    OTF2_EvtReaderCallbacks_SetLeaveCallback(ecb, leave_cb);
    /* Each location is read on its own: the merged reader stops at the
     * first location without events */
    for( uint64_t l = 0; l < locs.nb; l++ ) {
        OTF2_DefReader *dr = OTF2_Reader_GetDefReader(reader, locs.ids[l]);
        if( NULL != dr ) {
            OTF2_Reader_ReadAllLocalDefinitions(reader, dr, &nb);
            OTF2_Reader_CloseDefReader(reader, dr);
        }
        OTF2_EvtReader *er = OTF2_Reader_GetEvtReader(reader, locs.ids[l]);
        OTF2_Reader_RegisterEvtCallbacks(reader, er, ecb, &count);
        OTF2_Reader_ReadAllLocalEvents(reader, er, &nb);
        OTF2_Reader_CloseEvtReader(reader, er);
    }
    OTF2_EvtReaderCallbacks_Delete(ecb);
    OTF2_Reader_CloseDefFiles(reader);
    OTF2_Reader_CloseEvtFiles(reader);
    OTF2_Reader_Close(reader);
    free(locs.ids);
    return count;
}

int main(int argc, char *argv[])
{
    int64_t nb_binary, nb_otf2;

    if( 3 != argc ) {
        fprintf(stderr, "usage: %s <file.prof> <archive.otf2>\n", argv[0]);
        return 1;
    }
    nb_binary = count_binary_events(argv[1]);
    nb_otf2 = count_otf2_events(argv[2]);
    printf("%s: %"PRId64" events\n%s: %"PRId64" events\n", argv[1], nb_binary, argv[2], nb_otf2);
    if( nb_binary <= 0 || nb_binary != nb_otf2 ) {
        fprintf(stderr, "The traces differ\n");
        return 1;
    }
    return 0;
}
