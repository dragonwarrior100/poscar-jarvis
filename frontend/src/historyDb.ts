// Browser-local copies for a private JARVIS workspace. Keys group records by
// run so removing a recent entry also drops all of its structures and ZIP.
let opening: Promise<IDBDatabase> | undefined;
function database(): Promise<IDBDatabase> {
  if (!opening) {
    opening = new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open('poscar-jarvis-history', 1);
      request.onupgradeneeded = () => request.result.createObjectStore('records');
      request.onsuccess = () => {
        const db = request.result;
        db.onversionchange = () => { db.close(); opening = undefined; };
        resolve(db);
      };
      request.onerror = () => reject(request.error);
    }).catch(error => { opening = undefined; throw error; });
  }
  return opening;
}

async function transact<T>(
  mode: IDBTransactionMode, op: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  const db = await database();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('records', mode);
    const value = op(tx.objectStore('records'));
    tx.oncomplete = () => resolve(value.result);
    tx.onabort = () => reject(tx.error);
  });
}

export function readHistory<T>(id: string, key: string): Promise<T | undefined> {
  return transact('readonly', store => store.get([id, key]));
}

export async function writeHistory(id: string, key: string, value: unknown): Promise<void> {
  await transact('readwrite', store => store.put(value, [id, key]));
}

export async function removeHistory(id: string): Promise<void> {
  await transact('readwrite', store => store.delete(IDBKeyRange.bound([id], [id, []])));
}
