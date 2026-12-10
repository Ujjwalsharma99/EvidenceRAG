-- EvidenceRAG Stage 3B Part 1: owner-scoped document metadata and private PDFs.
-- Applying this migration changes the linked Supabase project. It is intentionally
-- not applied by the application or test suite.

create table if not exists public.documents (
    id uuid primary key default gen_random_uuid(),
    owner_id uuid not null references auth.users (id) on delete cascade,
    filename text not null
        check (char_length(filename) between 1 and 255)
        check (
            filename ~* '\.pdf$'
            and filename !~ '[[:cntrl:]]'
            and position('/' in filename) = 0
            and position(chr(92) in filename) = 0
        ),
    storage_path text not null unique,
    processing_status text not null default 'uploaded'
        check (processing_status in ('uploaded', 'processing', 'ready', 'failed')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    constraint documents_storage_path_is_owner_scoped
        check (storage_path = owner_id::text || '/' || id::text || '.pdf')
);

create index if not exists documents_owner_created_idx
    on public.documents (owner_id, created_at desc);

alter table public.documents enable row level security;
alter table public.documents force row level security;

revoke all on public.documents from anon;
grant select, insert, update, delete on public.documents to authenticated;

drop policy if exists documents_select_own on public.documents;
create policy documents_select_own
    on public.documents for select to authenticated
    using (owner_id = (select auth.uid()));

drop policy if exists documents_insert_own on public.documents;
create policy documents_insert_own
    on public.documents for insert to authenticated
    with check (owner_id = (select auth.uid()));

drop policy if exists documents_update_own on public.documents;
create policy documents_update_own
    on public.documents for update to authenticated
    using (owner_id = (select auth.uid()))
    with check (owner_id = (select auth.uid()));

drop policy if exists documents_delete_own on public.documents;
create policy documents_delete_own
    on public.documents for delete to authenticated
    using (owner_id = (select auth.uid()));

create or replace function public.set_documents_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists documents_updated_at on public.documents;
create trigger documents_updated_at
    before update on public.documents
    for each row execute function public.set_documents_updated_at();

-- Private bucket: only PDF objects, bounded by the application upload limit.
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('research-pdfs', 'research-pdfs', false, 52428800, array['application/pdf'])
on conflict (id) do update
set name = excluded.name,
    public = false,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;

drop policy if exists research_pdfs_select_own on storage.objects;
create policy research_pdfs_select_own
    on storage.objects for select to authenticated
    using (
        bucket_id = 'research-pdfs'
        and (storage.foldername(name))[1] = (select auth.uid())::text
        and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
    );

drop policy if exists research_pdfs_insert_own on storage.objects;
create policy research_pdfs_insert_own
    on storage.objects for insert to authenticated
    with check (
        bucket_id = 'research-pdfs'
        and (storage.foldername(name))[1] = (select auth.uid())::text
        and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
    );

drop policy if exists research_pdfs_update_own on storage.objects;
create policy research_pdfs_update_own
    on storage.objects for update to authenticated
    using (
        bucket_id = 'research-pdfs'
        and (storage.foldername(name))[1] = (select auth.uid())::text
        and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
    )
    with check (
        bucket_id = 'research-pdfs'
        and (storage.foldername(name))[1] = (select auth.uid())::text
        and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
    );

drop policy if exists research_pdfs_delete_own on storage.objects;
create policy research_pdfs_delete_own
    on storage.objects for delete to authenticated
    using (
        bucket_id = 'research-pdfs'
        and (storage.foldername(name))[1] = (select auth.uid())::text
        and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
    );


-- Restrictive boundaries ensure broader policies on the shared
-- storage.objects table cannot grant cross-user or anonymous access here.
drop policy if exists research_pdfs_select_boundary on storage.objects;
create policy research_pdfs_select_boundary
    on storage.objects as restrictive for select to public
    using (
        bucket_id <> 'research-pdfs'
        or (
            (storage.foldername(name))[1] = (select auth.uid())::text
            and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
        )
    );

drop policy if exists research_pdfs_insert_boundary on storage.objects;
create policy research_pdfs_insert_boundary
    on storage.objects as restrictive for insert to public
    with check (
        bucket_id <> 'research-pdfs'
        or (
            (storage.foldername(name))[1] = (select auth.uid())::text
            and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
        )
    );

drop policy if exists research_pdfs_update_boundary on storage.objects;
create policy research_pdfs_update_boundary
    on storage.objects as restrictive for update to public
    using (
        bucket_id <> 'research-pdfs'
        or (
            (storage.foldername(name))[1] = (select auth.uid())::text
            and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
        )
    )
    with check (
        bucket_id <> 'research-pdfs'
        or (
            (storage.foldername(name))[1] = (select auth.uid())::text
            and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
        )
    );

drop policy if exists research_pdfs_delete_boundary on storage.objects;
create policy research_pdfs_delete_boundary
    on storage.objects as restrictive for delete to public
    using (
        bucket_id <> 'research-pdfs'
        or (
            (storage.foldername(name))[1] = (select auth.uid())::text
            and name ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.pdf$'
        )
    );
